"""Reproduce combined validation and test plots from the repository root.

Run: python HMM_regime_forecasts/plot_forecast_comparison.py
Dependencies: requirements.txt.
Outputs: forecast_comparison_plots/ beside this script.
"""
from tempfile import TemporaryDirectory

from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

import hmm_regime_model as hmm
import jump_regime_model_tuned as jump


OUTPUT = hmm.HERE / "forecast_comparison_plots"
TEST_FILE = hmm.HERE.parent / "Data Work" / "portfolio_test.csv"
# Frozen setting for the checked-in tuned outputs. The current implementation
# uses regime-specific means, which reproduce the first saved validation origin.
JUMP_PENALTY = 150.0
COLORS = {"HMM": "#19638a", "Jump": "#a04418"}
ASSETS = list(hmm.ASSETS_EXPECTED)
KEY = ["rebalance_date", "month_ahead", "forecast_month"]


def saved_validation():
    forecasts = {}
    for name, folder in (("HMM", hmm.OUTPUT), ("Jump", jump.OUTPUT)):
        means = pd.read_csv(folder / "expected_returns.csv", parse_dates=["rebalance_date"])
        regimes = pd.read_csv(folder / "regime_probabilities.csv", parse_dates=["rebalance_date"])
        probabilities = regimes.melt("rebalance_date",
                                     [f"p_bear_month{k}" for k in range(1, hmm.HORIZON + 1)],
                                     var_name="month_ahead", value_name="bear_probability")
        probabilities["month_ahead"] = probabilities["month_ahead"].str.removeprefix(
            "p_bear_month").astype(int)
        forecasts[name] = means.merge(probabilities, on=KEY[:2], validate="one_to_one")
    return forecasts


def generate_test(returns, test, calendar, validation_months):
    rows = {name: [] for name in COLORS}
    origins = test.groupby(test.index.to_period("M")).head(1).index
    for i, origin in enumerate(origins):
        history = returns.loc[returns.index < origin]
        seed = validation_months + i
        sessions = hmm.forecast_sessions(calendar, origin)
        values = history.to_numpy()
        hmm_model = hmm.fit_hmm(values, seed=seed)
        hmm_state = hmm.filtered_state_probabilities(hmm_model, values)[-1]
        jump_model, jump_state = jump.fit_jump(history, seed=seed, penalty=JUMP_PENALTY)
        for name, model, state in (("HMM", hmm_model, hmm_state),
                                   ("Jump", jump_model, jump_state)):
            bear, means, _ = hmm.forecast_moments_exact(model, state, [len(s) for s in sessions])
            for k, dates in enumerate(sessions):
                rows[name].append(dict(rebalance_date=origin, month_ahead=k + 1,
                                       forecast_month=str(dates[0].to_period("M")),
                                       bear_probability=bear[k], **dict(zip(ASSETS, means[k]))))
        print(f"Test forecast {i + 1}/{len(origins)} for {origin.date()}", flush=True)
    return {name: pd.DataFrame(records) for name, records in rows.items()}


def complete_months(returns):
    """Compute realized simple returns and annualized volatility on complete months."""
    grouped = returns.groupby(returns.index.to_period("M"))
    first, last = returns.index[[0, -1]].to_period("M")
    calendar = hmm.xcals.get_calendar(
        hmm.CALENDAR, start=(first - 1).start_time, end=(last + 1).end_time.normalize())
    months = [month for month, block in grouped
              if block.index.equals(calendar.sessions_in_range(
                  month.start_time, month.end_time.normalize()).tz_localize(None))]
    realized = returns.add(1).groupby(returns.index.to_period("M")).prod().sub(1)
    realized["volatility"] = grouped["Equity"].std() * np.sqrt(252)
    return realized.reindex(months)


def compare(returns, forecasts, cutoff, test_start):
    folder = OUTPUT
    split = "Validation and test"
    folder.mkdir(parents=True, exist_ok=True)
    months = returns.index.to_period("M").unique()
    origins = returns.groupby(returns.index.to_period("M")).head(1).index
    expected = pd.MultiIndex.from_product([origins, range(1, hmm.HORIZON + 1)], names=KEY[:2])
    realized = complete_months(returns)
    for name, frame in forecasts.items():
        actual = frame.set_index(KEY[:2]).index
        if not actual.is_unique or len(actual) != len(expected) or len(expected.difference(actual)):
            raise ValueError(f"{split}: {name} forecast keys do not match the split's monthly origins")
        target = pd.PeriodIndex(frame["forecast_month"], freq="M")
        if not (target == frame["rebalance_date"].dt.to_period("M") + (frame["month_ahead"] - 1)).all():
            raise ValueError(f"{split}: {name} forecast months do not match the stated horizons")

    regime_fig = Figure(figsize=(12, 8), layout="constrained")
    return_fig = Figure(figsize=(15, 9), layout="constrained")
    regime_axes = regime_fig.subplots(hmm.HORIZON, 1, sharex=True, sharey=True)
    return_axes = return_fig.subplots(len(ASSETS), 1, sharex=True)
    regime_fig.suptitle(f"{split.title()} | Forecast bear probability and historical regime proxy")
    return_fig.suptitle(f"{split.title()} | One-month-ahead expected and realized returns")
    boundary = test_start.to_period("M").start_time
    for ax, asset in zip(return_axes, ASSETS):
        ax.set_title(asset)
        ax.axhline(0, color="#aaaaaa", linewidth=.7)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.plot(months.to_timestamp(), realized[asset].reindex(months), color="#777777",
                linewidth=1, alpha=.7, label="Realized return")
    notes = [
        f"# {split.title()} forecast comparison", "",
        f"Daily data run from {returns.index[0].date()} through {returns.index[-1].date()}.",
        f"The historical proxy labels complete months high volatility when annualized realized "
        f"equity volatility exceeds the training median ({cutoff:.1%}). Shading marks those "
        f"months. Model lines show forecast average bear-state occupancy. A forecast above "
        f"50% is classified as bear for the agreement counts below.",
        "Forecasts are plotted by target month. Realized returns are compounded from daily "
        "returns. Partial months appear only in forecast lines and are excluded from error "
        "and agreement calculations.", "",
        f"The test target months begin in {boundary:%B %Y}. Some longer-horizon forecasts "
        "for the first test months were issued at validation rebalances.", "",
    ]
    for k, regime_ax in enumerate(regime_axes, start=1):
        regime_ax.set_title(f"{k}-month-ahead forecast")
        regime_ax.axhline(.5, color="#777777", linestyle=":", linewidth=1)
        regime_ax.set_ylim(-.03, 1.03)
        regime_ax.yaxis.set_major_formatter(PercentFormatter(1))
        for month in realized.index[realized["volatility"] > cutoff]:
            regime_ax.axvspan(month.start_time, (month + 1).start_time, color="#f3ce78",
                              alpha=.4, label="Historical high volatility")
        notes.extend([f"## {k}-month-ahead forecasts", ""])
        paths = {}
        for name, frame in forecasts.items():
            path = frame.loc[frame["month_ahead"].eq(k)].copy()
            path.index = pd.PeriodIndex(path["forecast_month"], freq="M")
            path = path.reindex(months)
            paths[name] = path
            prob = path["bear_probability"].dropna()
            observed = realized["volatility"].reindex(prob.index).dropna()
            bear = prob > .5
            agreement = bear.loc[observed.index].eq(observed > cutoff).sum()
            regime_ax.plot(prob.index.to_timestamp(), prob, marker=".", color=COLORS[name], label=name)
            notes.append(f"- **{name} regimes.** Bear in {bear.sum()} of {len(bear)} forecast months. "
                         f"Bear probability went from {prob.iloc[0]:.0%} to {prob.iloc[-1]:.0%} "
                         f"and peaked at {prob.max():.0%} in {prob.idxmax().strftime('%b %Y')}. "
                         f"The classification agreed with the historical proxy in "
                         f"{agreement} of {len(observed)} complete months with forecasts.")
        notes.append("")
        for ax, asset in zip(return_axes, ASSETS):
            actual = realized[asset].reindex(months)
            for name, path in paths.items():
                series = path[asset].dropna()
                if k == 1:
                    ax.plot(months.to_timestamp(), path[asset], color=COLORS[name],
                            linewidth=1.7, label=name)
                mae = (series - actual).abs().mean()
                direction = "rose" if series.iloc[-1] > series.iloc[0] else "fell"
                if series.iloc[-1] == series.iloc[0]:
                    direction = "held steady"
                notes.append(f"- **{asset}, {name}.** The forecast {direction} from "
                             f"{series.iloc[0]:+.2%} to {series.iloc[-1]:+.2%}. "
                             f"Its range was {series.min():+.2%} to {series.max():+.2%}, "
                             f"with mean absolute error of {100 * mae:.2f} percentage points.")
        notes.append("")

    for fig, axes, filename in ((regime_fig, regime_axes, "regimes.png"),
                                (return_fig, return_axes, "expected_returns.png")):
        for ax in axes:
            ax.axvline(boundary, color="#404040", linestyle="-.", linewidth=1, label="Test begins")
            locator = AutoDateLocator(minticks=4, maxticks=7)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
            ax.set_xlim(months[0].start_time, (months[-1] + 1).start_time)
            ax.grid(axis="y", alpha=.22)
        first = axes[0]
        handles, labels = first.get_legend_handles_labels()
        legend = dict(zip(labels, handles))
        if fig is return_fig:
            first.legend(legend.values(), legend.keys(), loc="lower left",
                         bbox_to_anchor=(0, 1.12), ncol=4, fontsize=14,
                         handlelength=3, frameon=False)
        else:
            first.legend(legend.values(), legend.keys(), loc="best", fontsize=8)
        with TemporaryDirectory(dir=folder) as staging:
            staged_figure = folder.joinpath(staging, filename)
            fig.savefig(staged_figure, dpi=170)
            staged_figure.replace(folder / filename)
    (folder / "trends.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Saved {split} plots and trends to {folder}", flush=True)


def main():
    train, history, validation, _ = hmm.load_returns(hmm.HERE)
    cutoff = complete_months(train)["volatility"].median()
    validation_forecasts = saved_validation()

    test = pd.read_csv(TEST_FILE, index_col=0, parse_dates=True).sort_index()
    if (test.empty or test.index.hasnans or not test.index.is_unique
            or set(test.columns) != set(ASSETS) or test.index[0] <= history.index[-1]):
        raise ValueError(f"Invalid test split in {TEST_FILE}")
    test = test[ASSETS].astype(float)
    if not np.isfinite(test.to_numpy()).all() or (test <= -1).any().any():
        raise ValueError("Test returns must be finite and greater than -100%")
    returns = pd.concat([history, test])
    calendar = hmm.make_calendar(returns, test)
    test_forecasts = generate_test(returns, test, calendar, validation.index.to_period("M").nunique())
    forecasts = {
        name: pd.concat([validation_forecasts[name], test_forecasts[name]], ignore_index=True)
        for name in COLORS
    }
    compare(pd.concat([validation, test]), forecasts, cutoff, test.index[0])
    # Retire the split PNGs generated by the previous layout.
    for split in ("validation", "test"):
        for filename in ("regimes.png", "expected_returns.png"):
            (OUTPUT / split / filename).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
