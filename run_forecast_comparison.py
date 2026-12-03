"""Validation comparison of native HMM/Jump, conditional regression and static means.

Uses the existing CVaR MPO solvers and unchanged joint scenario distributions.
The conditional regression selects the most likely MONTH-END regime separately
for each planning stage, using forecast probabilities available at the origin.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from regime_cvar import (MAX_SHARPE_ANNUAL_RF, PROJECT, POLICIES, UPPER, cvar,
                         optimize_forecast_cvar, validate_forecast)
from run_regime_cvar import (load_returns, load_mean_table, means_at, performance,
                            scenario_diagnostics, plain, sha, write_json,
                            DEFAULT_N_SCENARIOS, require_scenario_count)
import scenario_generation as generators

HERE = Path(__file__).resolve().parent
FORECAST_RESULTS = HERE/'forecast_comparison_results_rf4'
FORECASTS = PROJECT/'2-State HMM'
ASSETS = cvar.ASSETS
EXPERIMENTS = {
    'hmm': ('HMM', 'HMM'),
    'jump': ('Jump Model', 'Jump Model'),
    'regression_hmm': ('Regime regression', 'HMM'),
    'regression_dcc': ('Regime regression', 'DCC GARCH'),
    'static_dcc': ('Static regression', 'DCC GARCH'),
}
SCENARIO_SOURCES = ('HMM', 'Jump Model', 'DCC GARCH')


def load_conditional_forecasts(path):
    frame = pd.read_csv(path)
    required = {'rebalance_date', 'information_date', 'origin_type', 'month_ahead',
        'forecast_month', 'p_bull_month_end', 'p_bear_month_end',
        *[f'{asset}_conditional_on_{state}_end' for asset in ASSETS for state in ('bull', 'bear')]}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing conditional forecast columns: {required-set(frame.columns)}')
    # Forward forecasts beyond validation are explicitly excluded from this run.
    frame = frame[frame.origin_type == 'validation'].copy()
    for column in ('rebalance_date', 'information_date'):
        frame[column] = pd.to_datetime(frame[column], errors='raise')
        if frame[column].isna().any():
            raise ValueError('Conditional forecast dates cannot be missing')
    if (frame.empty or frame.duplicated(['rebalance_date', 'month_ahead']).any()
            or (frame.information_date >= frame.rebalance_date).any()):
        raise ValueError('Conditional forecasts have duplicate keys or invalid information dates')
    probabilities = frame[['p_bull_month_end', 'p_bear_month_end']].to_numpy(float)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1., atol=1e-9, rtol=0)):
        raise ValueError('Conditional month-end regime probabilities must sum to one')
    if np.any(probabilities[:, 0] == probabilities[:, 1]):
        raise ValueError('A tied regime forecast needs an explicit selection rule')
    conditional = frame[[f'{a}_conditional_on_{s}_end' for a in ASSETS for s in ('bull', 'bear')]].to_numpy(float)
    if not np.isfinite(conditional).all() or (conditional <= -1).any():
        raise ValueError('Conditional mean returns must be finite and greater than -1')
    return frame


def conditional_means_at(table, origin, history_end):
    rows = table[table.rebalance_date == origin].sort_values('month_ahead').copy()
    if not np.array_equal(rows.month_ahead, [1, 2, 3]):
        raise ValueError(f'Conditional forecasts must have all three stages at {origin}')
    if (rows.information_date > history_end).any():
        raise ValueError('Conditional forecasts use information beyond the available history')
    months = [str(origin.to_period('M')+k) for k in range(3)]
    if rows.forecast_month.tolist() != months:
        raise ValueError('Conditional forecast months disagree with the planning months')
    rows['selected_regime'] = np.where(rows.p_bull_month_end > rows.p_bear_month_end, 'bull', 'bear')
    means = np.array([[row[f'{asset}_conditional_on_{row.selected_regime}_end'] for asset in ASSETS]
                      for _, row in rows.iterrows()], float)
    return means, rows


def load_native(folder):
    means = load_mean_table(folder/'expected_returns.csv')
    probabilities = pd.read_csv(folder/'regime_probabilities.csv',
        parse_dates=['rebalance_date', 'information_date'])
    if (probabilities.rebalance_date.duplicated().any() or probabilities.information_date.isna().any()
            or (probabilities.information_date >= probabilities.rebalance_date).any()):
        raise ValueError(f'Invalid native forecast information dates: {folder}')
    schedule = pd.read_csv(folder/'forecast_trading_days.csv', parse_dates=['rebalance_date'])
    if schedule.duplicated(['rebalance_date', 'month_ahead']).any():
        raise ValueError(f'Duplicate schedule stages: {folder}')
    return means, probabilities, schedule


def validate_native_at(native, archive, origin, history_end, periods, n_scenarios):
    means_table, probabilities, schedule = native
    key = str(origin.date())
    if key not in archive:
        raise ValueError(f'Missing native scenario origin {key}')
    cube = archive[key]
    if cube.ndim != 3 or cube.shape[1:] != (3, 3) or len(cube) < n_scenarios:
        raise ValueError(f'{key}: native scenarios must contain at least {n_scenarios} three-month paths')
    cube = cube[:n_scenarios].astype(float)
    means = means_at(means_table, origin, 3)
    probability = probabilities[probabilities.rebalance_date == origin]
    if len(probability) != 1 or probability.iloc[0].information_date != history_end:
        raise ValueError(f'{key}: native information date must match the last prior observation')
    probability = probability.iloc[0]
    p = [probability.p_bear_today, *[probability[f'p_bear_month{k}'] for k in (1, 2, 3)]]
    if not np.isfinite(p).all() or np.any(np.asarray(p) < 0) or np.any(np.asarray(p) > 1):
        raise ValueError('Invalid native regime probabilities')
    timetable = schedule[schedule.rebalance_date == origin].sort_values('month_ahead')
    days = [len(period) for period in periods]
    if (not np.array_equal(timetable.month_ahead, [1, 2, 3])
            or not np.array_equal(timetable.trading_days, days)
            or timetable.first_trading_date.tolist() != [str(p[0].date()) for p in periods]
            or timetable.last_trading_date.tolist() != [str(p[-1].date()) for p in periods]
            or timetable.forecast_month.tolist() != [str(origin.to_period('M')+k) for k in range(3)]):
        raise ValueError(f'Native scenario calendar disagrees at {key}')
    validate_forecast(cube, means, days)
    return cube, means, probability


def markdown_table(summary):
    text = '| Policy | Forecasts | Scenarios | H | Net return | Ann. Sharpe | Max drawdown | BTC | Equities | Bonds |\n'
    text += '|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for _, row in summary.iterrows():
        policy = 'Min CVaR' if row.policy == 'min_cvar' else 'Matched return'
        text += (f'| {policy} | {row.forecast} | {row.scenarios} | {row.horizon} | '
            f'{row.net_total_return:.2%} | {row.net_sharpe_zero_rf:.3f} | {row.net_max_drawdown:.2%} | '
            f'{row.average_BTC:.2%} | {row.average_Equity:.2%} | {row.average_Bond:.2%} |\n')
    return text


def run(*, output=FORECAST_RESULTS, n_scenarios=DEFAULT_N_SCENARIOS, seed=42, limit_months=None):
    output = Path(output).resolve()
    generators.ForecastConfig(n_scenarios=n_scenarios, seed=seed)
    if limit_months is not None and (not isinstance(limit_months, int) or limit_months < 1):
        raise ValueError('limit_months must be a positive integer')
    train_path = PROJECT/'Data'/'portfolio_train.csv'
    validation_path = PROJECT/'Data'/'portfolio_validation.csv'
    train, validation = load_returns(train_path), load_returns(validation_path)
    if train.index[-1] >= validation.index[0]:
        raise ValueError('Training must strictly precede validation')
    groups = list(validation.groupby(validation.index.to_period('M')))
    if limit_months:
        groups = groups[:limit_months]
    calendar = xcals.get_calendar('XNYS',
        start=str((train.index[0].to_period('M')-1).start_time.date()),
        end=str((validation.index[-1].to_period('M')+3).end_time.date()))
    if not validation.index.equals(calendar.sessions_in_range(validation.index[0], validation.index[-1])):
        raise ValueError('Validation must contain every NYSE session in its date range')
    native_folders = {'HMM': FORECASTS/'HMM Forecasts', 'Jump Model': FORECASTS/'Jump Model Forecasts'}
    native = {name: load_native(folder) for name, folder in native_folders.items()}
    conditional_path = FORECASTS/'Regression Forecasts'/'Regime-dependent'/'hmm_regime_conditional_returns.csv'
    static_path = FORECASTS/'Regression Forecasts'/'Static'/'walk_forward_validation_expected_returns_h1_h3.csv'
    conditional = load_conditional_forecasts(conditional_path)
    static = load_mean_table(static_path, require_information_date=True)
    inputs = [train_path, validation_path, conditional_path, static_path]
    for folder in native_folders.values():
        inputs.extend(folder/name for name in ('expected_returns.csv', 'cvar_scenarios.npz',
                                               'regime_probabilities.csv', 'forecast_trading_days.csv'))
    sources = [Path(__file__), HERE/'regime_cvar.py', HERE/'run_regime_cvar.py',
               Path(cvar.__file__), Path(generators.__file__)]
    protocol = {'experiments': {key: {'forecast': mean, 'scenarios': scenario}
                               for key, (mean, scenario) in EXPERIMENTS.items()},
        'policies': list(POLICIES), 'horizons': [1, 3], 'alpha': .95, 'risk_aversion': .5,
        'return_reward': 0., 'cost_rate': .001, 'upper': list(UPPER), 'risk_free': MAX_SHARPE_ANNUAL_RF,
        'n_scenarios': n_scenarios, 'seed': seed, 'solver': 'exact cuts with full-LP fallback',
        'selection': 'Higher forecast month-end regime probability separately at each stage; reject exact ties',
        'scenario_mean_translation': False, 'scenario_regime_filtering': False,
        'regime_volatility_overlay': False, 'initial_holdings': [0., 0., 0.],
        'rebalance': 'Monthly; execute stage one with exact self-financing fees and daily drift',
        'risk': 'Sum of stage CVaRs; no nested or terminal-wealth CVaR',
        'evaluation_start': str(groups[0][1].index[0].date()),
        'evaluation_end': str(groups[-1][1].index[-1].date()), 'evaluation_months': len(groups)}
    environment = {name: importlib.metadata.version(name) for name in ('numpy', 'pandas', 'scipy', 'arch', 'exchange-calendars')}
    identity = {'protocol': protocol, 'environment': environment,
                'input_sha256': {str(p): sha(p) for p in inputs},
                'source_sha256': {str(p): sha(p) for p in sources}}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest_path = output/'run_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous['fingerprint'] != fingerprint:
            raise ValueError('Different inputs/code/settings: select a new --output folder')
        if previous['completed']:
            for path, checksum in previous['output_sha256'].items():
                if sha(output/path) != checksum:
                    raise ValueError(f'Completed output changed: {path}')
            summary = pd.read_csv(output/'portfolio_summary.csv')
            print('Reusing verified completed comparison.\n'+markdown_table(summary), flush=True)
            return summary
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'protocol.json', protocol)
    write_json(manifest_path, {**identity, 'fingerprint': fingerprint, 'completed': False})
    log_path = output/'run.log'
    log_path.write_text('', encoding='utf-8')

    def emit(text):
        print(text, flush=True)
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(text+'\n')

    states = {(experiment, policy, horizon): {'prior': np.zeros(3), 'wealth': 1.}
              for experiment in EXPERIMENTS for policy in POLICIES for horizon in (1, 3)}
    monthly, daily, planned, mean_rows, selections, diagnostics, correlations, regime_rows = ([] for _ in range(8))
    elapsed = validation.iloc[:0]
    started = time.monotonic()
    with ExitStack() as stack:
        archives = {name: stack.enter_context(np.load(folder/'cvar_scenarios.npz', allow_pickle=False))
                    for name, folder in native_folders.items()}
        for i, (month, block) in enumerate(groups):
            tick = time.monotonic()
            origin, key = block.index[0], str(block.index[0].date())
            history = pd.concat([train, elapsed])
            history_end = history.index[-1]
            if history_end >= origin:
                raise AssertionError('History includes the current/future decision date')
            periods = tuple(calendar.sessions_in_range((month+k).start_time, (month+k).end_time.normalize())
                            for k in range(3))
            days = np.array([len(period) for period in periods])
            if not block.index.equals(periods[0][:len(block)]):
                raise ValueError('Evaluation block must begin at the first session of the month')
            complete = block.index.equals(periods[0])
            if not complete and i != len(groups)-1:
                raise ValueError('Only the final evaluation month may be incomplete')
            cubes, native_means, probabilities = {}, {}, {}
            for name in native_folders:
                cubes[name], native_means[name], probabilities[name] = validate_native_at(
                    native[name], archives[name], origin, history_end, periods, n_scenarios)
                regime_rows.append({'source': name, **probabilities[name].to_dict()})
            regression_mu, selected = conditional_means_at(conditional, origin, history_end)
            # The regression file supplies its own forecast probabilities. Check
            # these agree with the corresponding supplied HMM, rather than using
            # an observed future regime or the Jump Model's regime labels.
            hmm_end = [probabilities['HMM'][f'p_bear_month{k}_end'] for k in (1, 2, 3)]
            if not np.allclose(selected.p_bear_month_end, hmm_end, atol=1e-8, rtol=0):
                raise ValueError('Regression and supplied HMM forecast probabilities disagree')
            selections.extend(selected.to_dict('records'))
            static_mu = means_at(static, origin, 3)
            static_rows = static[static.rebalance_date == origin].sort_values('month_ahead')
            if (static_rows.information_date > history_end).any():
                raise ValueError('Static mean forecasts exceed the available information cutoff')
            means = {'hmm': native_means['HMM'], 'jump': native_means['Jump Model'],
                     'regression_hmm': regression_mu, 'regression_dcc': regression_mu, 'static_dcc': static_mu}
            for experiment, (_, scenario) in EXPERIMENTS.items():
                if scenario != 'DCC GARCH':
                    validate_forecast(cubes[scenario], means[experiment], days)
            cache_path = output/'forecasts'/f'{key}.npz'
            if cache_path.exists():
                with np.load(cache_path, allow_pickle=False) as saved:
                    metadata = json.loads(str(saved['metadata']))
                    if metadata['fingerprint'] != fingerprint:
                        raise ValueError('Scenario cache belongs to another comparison')
                    for name in SCENARIO_SOURCES:
                        cached = saved[name]
                        require_scenario_count(len(cached), n_scenarios, label=f'{name} cache at {key}')
                        if hashlib.sha256(cached.tobytes()).hexdigest() != metadata['array_sha256'][name]:
                            raise ValueError('Scenario cache checksum failed')
                        if name in cubes and not np.array_equal(cached, cubes[name]):
                            raise ValueError('Native scenario cache differs from the input archive')
                        cubes[name] = cached
                    for experiment in EXPERIMENTS:
                        if not np.array_equal(saved['means_'+experiment], means[experiment]):
                            raise ValueError('Cached mean forecasts differ from current inputs')
                    if not np.array_equal(saved['holding_days'], days):
                        raise ValueError('Cached calendar differs from current inputs')
            else:
                forecast = generators.generate_scenarios(history, origin, periods, i,
                    n_scenarios=n_scenarios, seed=seed)
                cubes['DCC GARCH'] = forecast.returns['DCC GARCH']
                require_scenario_count(len(cubes['DCC GARCH']), n_scenarios, label=f'Generated DCC-GARCH at {key}')
                metadata = {'fingerprint': fingerprint, 'information_date': str(history_end.date()),
                    'dcc_generator': forecast.metadata,
                    'array_sha256': {name: hashlib.sha256(cube.tobytes()).hexdigest() for name, cube in cubes.items()}}
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                pending = cache_path.with_suffix('.tmp.npz')
                np.savez_compressed(pending, **cubes, **{'means_'+k: v for k, v in means.items()},
                    holding_days=days, metadata=json.dumps(metadata, default=plain, allow_nan=False))
                pending.replace(cache_path)
            for name in SCENARIO_SOURCES:
                native_mean = (native_means[name] if name in native_means else cubes[name].mean(axis=0))
                d, corr = scenario_diagnostics(origin, name, cubes[name], native_mean, days)
                diagnostics.extend(d)
                correlations.extend(corr)
            cuts = {source: cvar.CVaRCutPool() for source in SCENARIO_SOURCES}
            plans = {}
            for experiment, (forecast_label, scenario) in EXPERIMENTS.items():
                cube, mu = cubes[scenario], means[experiment]
                validate_forecast(cube, mu, days)
                for k in range(3):
                    regime = selected.iloc[k].selected_regime if experiment.startswith('regression_') else 'native'
                    info_date = (selected.iloc[k].information_date if experiment.startswith('regression_') else
                        static_rows.iloc[k].information_date if experiment == 'static_dcc' else history_end)
                    row = {'origin': key, 'experiment': experiment, 'forecast': forecast_label, 'scenarios': scenario,
                        'stage': k+1, 'forecast_month': str(month+k), 'information_date': str(info_date.date()),
                        'selected_regime': regime, **dict(zip(ASSETS, mu[k]))}
                    if experiment == 'static_dcc':
                        row.update({f'method_{asset}': static_rows.iloc[k].get(f'method_{asset}', '') for asset in ASSETS})
                    mean_rows.append(row)
                for policy in POLICIES:
                    for h in (1, 3):
                        plans[experiment, policy, h] = optimize_forecast_cvar(cube[:, :h],
                            states[experiment, policy, h]['prior'], days[:h], mu[:h], policy=policy,
                            mean_source=forecast_label, scenario_source=scenario, cut_pool=cuts[scenario])
            write_json(output/'decisions'/f'{key}.json', {'origin': key, 'information_date': str(history_end.date()),
                'forecast_sha256': sha(cache_path), 'current_month_outcomes_supplied_to_decisions': 0,
                'plans': {f'{e} | {p} | H={h}': asdict(plan) for (e, p, h), plan in plans.items()}})
            for (experiment, policy, h), plan in plans.items():
                label, scenario = EXPERIMENTS[experiment]
                state = states[experiment, policy, h]
                execution = cvar.execute_first_period(plan, block.to_numpy(), initial_wealth=state['wealth'])
                first = plan.first_weights
                net_distribution = (1-execution.fee_fraction)*(1+cubes[scenario][:, 0] @ first)-1
                net_var, net_es = cvar.loss_var_cvar(net_distribution)
                floor = plan.metadata['gross_return_targets']
                common = {'experiment': experiment, 'forecast': label, 'scenarios': scenario,
                          'policy': policy, 'horizon': h, 'origin': key}
                monthly.append({**common, **dict(zip(ASSETS, first)), 'complete_month': complete,
                    'days': len(block), 'gross_return': execution.gross_period_return,
                    'net_return': execution.net_period_return, 'ending_wealth': execution.ending_wealth,
                    'fee_fraction': execution.fee_fraction,
                    'one_way_turnover': .5*np.abs(first-state['prior']).sum() if state['prior'].any() else 0.,
                    'expected_return': plan.expected_returns[0], 'return_floor': None if floor is None else floor[0],
                    'gross_forecast_cvar': plan.forecast_cvar[0], 'net_forecast_var': net_var,
                    'net_forecast_cvar': net_es})
                for date, gross, net in zip(block.index, execution.gross_daily_returns, execution.net_daily_returns):
                    daily.append({**common, 'date': str(date.date()), 'gross_return': gross, 'net_return': net})
                for k in range(h):
                    planned.append({**common, 'stage': k+1, 'forecast_month': str(month+k),
                        **dict(zip(ASSETS, plan.weights[k])), 'expected_return': plan.expected_returns[k],
                        'return_floor': None if floor is None else floor[k], 'forecast_cvar': plan.forecast_cvar[k],
                        'estimated_cost': plan.estimated_costs[k]})
                states[experiment, policy, h] = {'prior': execution.ending_weights, 'wealth': execution.ending_wealth}
            elapsed = pd.concat([elapsed, block])
            emit(f'{i+1:02d}/{len(groups)} {key} | stage regimes={selected.selected_regime.tolist()} | '
                 f'20 portfolios | {time.monotonic()-tick:.1f}s')
            emit('  Selected conditional means (Equity, Bond, BTC): '+np.array2string(regression_mu, precision=6))
    monthly, daily, planned, inputs_frame, selected_frame, diagnostic_frame, correlation_frame, regime_frame = map(
        pd.DataFrame, (monthly, daily, planned, mean_rows, selections, diagnostics, correlations, regime_rows))
    summary = []
    for experiment, policy, h in states:
        m = monthly[(monthly.experiment == experiment) & (monthly.policy == policy) & (monthly.horizon == h)]
        d = daily[(daily.experiment == experiment) & (daily.policy == policy) & (daily.horizon == h)]
        np.testing.assert_allclose(np.prod(1+d.net_return), m.ending_wealth.iloc[-1], atol=1e-10)
        forecast, scenario = EXPERIMENTS[experiment]
        summary.append({'experiment': experiment, 'forecast': forecast, 'scenarios': scenario,
                        'policy': policy, 'horizon': h, **performance(d, m)})
    summary = pd.DataFrame(summary)
    # With the unchanged minimum-CVaR formula, means cannot create distinct
    # allocations when scenarios, constraints, costs and starting holdings match.
    for source_experiment, other_experiment in [('hmm', 'regression_hmm'), ('regression_dcc', 'static_dcc')]:
        for h in (1, 3):
            a = monthly[(monthly.experiment == source_experiment) & (monthly.policy == 'min_cvar') & (monthly.horizon == h)]
            b = monthly[(monthly.experiment == other_experiment) & (monthly.policy == 'min_cvar') & (monthly.horizon == h)]
            np.testing.assert_allclose(a[list(ASSETS)], b[list(ASSETS)], atol=2e-5, rtol=0)
            np.testing.assert_allclose(a.net_return, b.net_return, atol=2e-6, rtol=0)
    tables = {'portfolio_summary': summary, 'portfolio_monthly': monthly, 'portfolio_daily': daily,
        'planned_allocations': planned, 'expected_returns': inputs_frame, 'conditional_selections': selected_frame,
        'scenario_statistics': diagnostic_frame, 'scenario_correlations': correlation_frame,
        'regime_inputs': regime_frame}
    for name, frame in tables.items():
        frame.to_csv(output/f'{name}.csv', index=False)
    table = markdown_table(summary)
    (output/'summary_table.md').write_text(table, encoding='utf-8')
    report = '# Forecast validation comparison\n\n'
    report += f"Validation: {protocol['evaluation_start']} through {protocol['evaluation_end']}; monthly rebalancing.\n\n"
    report += table+'\n'
    report += ('Net return is the cumulative realized return after trading fees. Sharpe is '
        'sqrt(252) times the mean net daily return divided by its sample standard deviation, '
        'using a zero risk-free rate. Drawdown is calculated from daily net wealth. Allocations '
        'are arithmetic averages of the executed monthly target weights, not future planned '
        'weights or averages of drifted daily holdings.\n\n'
        'Both policies use CVaR95, risk aversion 0.5, 10-bps trading costs, full investment, '
        'long-only weights, a 20% BTC cap, initial cash, and no terminal liquidation. Both '
        'minimize summed stage CVaR plus costs; matched return additionally imposes the '
        'max-Sharpe floor (forecast mean dot reference weights minus 1e-6 per holding day). '
        'The reference compounds a 4% annual risk-free rate over each holding period. '
        'Reference covariance is calculated from the unshifted scenario ensemble.\n\n'
        'HMM and Jump Model use their respective supplied mean forecasts and scenario archives. '
        'Regime regression selects bull or bear conditional mean vectors independently for '
        'each stage using the larger supplied month-end probability. It uses neither a '
        'probability-weighted mean nor the realized future regime. Its two variants use the '
        'same selected means with unchanged HMM or DCC-GARCH scenarios. Scenario paths are '
        'not filtered, reweighted, shifted, or rescaled to the selected regime. Static '
        'regression uses the supplied Static CSV, including its published method labels, '
        'with the exact same DCC-GARCH cube as the regime regression DCC variant. No extra '
        'volatility scaling or regime-based risk penalty is applied.\n\n'
        'Changing mean forecasts alone cannot affect minimum CVaR; the equal-scenario '
        'minimum-CVaR pairs are checked for equal allocations and returns. The same '
        'principle explains duplicate rows in this table. Scenarios are stage-additive '
        'risk inputs, so preserved cross-month paths do not turn this optimizer into a '
        'nested or terminal-wealth risk model. H=1 and H=3 both rebalance every month.\n\n'
        f'Each scenario source uses {n_scenarios:,} paths per origin. DCC scenarios are generated '
        'with seed 42 and the chronological origin index. Native scenarios retain their '
        'original joint path ordering. '
        'DCC retains its five-year rolling estimation window. The supplied native forecast '
        'files are not refitted; information dates and calendar alignment are checked, but '
        'their original model training and model-selection history cannot be independently '
        'proven from these exports. Test returns and post-validation forecasts are excluded.\n\n'
        'See conditional_selections.csv for all selected regimes and both conditional '
        'vectors; expected_returns.csv for exact optimizer means; forecasts/*.npz for '
        'all raw cubes and mean arrays; decisions/*.json for plans saved before execution; '
        'portfolio_monthly.csv for individual allocations. portfolio_summary.csv also '
        'contains monthly CVaR and risk calibration diagnostics. Results cover only 28 '
        'validation months and do not establish statistical superiority.\n')
    (output/'report.md').write_text(report, encoding='utf-8')
    emit('\n'+table)
    emit(f'Elapsed: {time.monotonic()-started:.1f}s. Output: {output}')
    write_json(manifest_path, {**identity, 'fingerprint': fingerprint, 'completed': True,
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'output_sha256': {str(p.relative_to(output).as_posix()): sha(p) for p in sorted(output.rglob('*'))
                          if p.is_file() and p != manifest_path}})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=FORECAST_RESULTS)
    parser.add_argument('--n-scenarios', type=int, default=DEFAULT_N_SCENARIOS)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit-months', type=int)
    run(**vars(parser.parse_args()))
