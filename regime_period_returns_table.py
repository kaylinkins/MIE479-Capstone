"""Cumulative net return of regime-aware and regime-switching portfolios by period.

Builds the report table "Cumulative net return of regime-aware and regime-switching
portfolios by period (H=3)" from the validation results written by
run_validation_v1.py. It reads only these saved files:

    Regime Aware CVaR Results v1/portfolio_monthly.csv
    Regime Aware MVO Results v1/portfolio_monthly.csv
    Regime Switching CVaR Results v1/portfolio_monthly.csv
    Regime Switching MVO Results v1/portfolio_monthly.csv

Months are grouped by the common first-stage HMM label (column common_regime),
the same labels used for the bull and bear rows of the performance tables:
    Bull months             every month labelled bull
    Bear months, 2022       bear-labelled months in 2022
    Bear months, 2023-2024  bear-labelled months in 2023 and 2024
Each cell is the compounded net return over those months, not annualized:
prod(1 + monthly net return) - 1.

Run after run_validation_v1.py:
    python regime_period_returns_table.py
Writes regime_period_returns_table.csv and .md next to the results folders.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FORECASTS = ("HMM", "Jump Model")
LABELS = {"HMM": "HMM", "Jump Model": "JM"}
COLUMNS = (("Regime Aware", "CVaR"), ("Regime Switching", "CVaR"),
           ("Regime Aware", "MVO"), ("Regime Switching", "MVO"))
HEADERS = ("Regime-Aware CVaR (%)", "Regime-Switching CVaR (%)",
           "Regime-Aware MVO (%)", "Regime-Switching MVO (%)")
PERIODS = (
    ("Bull months", lambda m: m.common_regime.eq("bull")),
    ("Bear months, 2022", lambda m: m.common_regime.eq("bear") & m.origin.dt.year.eq(2022)),
    ("Bear months, 2023–2024", lambda m: m.common_regime.eq("bear") & m.origin.dt.year.isin([2023, 2024])),
)


def find_results_root():
    """Folder holding the four 'Results v1' folders: this file's folder or a parent."""
    here = Path(__file__).resolve().parent
    for folder in (here, *here.parents):
        if all((folder / f"{policy} {optimizer} Results v1").is_dir() for policy, optimizer in COLUMNS):
            return folder
    raise FileNotFoundError("Run run_validation_v1.py first: the four 'Results v1' folders were not found")


def load_monthly(root):
    frames = {}
    for policy, optimizer in COLUMNS:
        path = root / f"{policy} {optimizer} Results v1" / "portfolio_monthly.csv"
        frames[policy, optimizer] = pd.read_csv(path, parse_dates=["origin"])
    # every run must cover the same months with the same common HMM labels
    reference = frames[COLUMNS[0]][["forecast", "origin", "common_regime"]].reset_index(drop=True)
    for key, frame in frames.items():
        pd.testing.assert_frame_equal(frame[["forecast", "origin", "common_regime"]].reset_index(drop=True),
                                      reference, obj=f"{key} month labels")
    return frames


def build_table(frames):
    rows = []
    for forecast in FORECASTS:
        for period, select in PERIODS:
            row = {"Forecasts": LABELS[forecast], "Period": period}
            counts = set()
            for key, header in zip(COLUMNS, HEADERS):
                monthly = frames[key][frames[key].forecast.eq(forecast)]
                chosen = monthly[select(monthly)]
                counts.add(len(chosen))
                row[header] = 100 * ((1 + chosen.net_return).prod() - 1)
            if len(counts) != 1:
                raise ValueError(f"{forecast}, {period}: runs cover different numbers of months")
            row["Months"] = counts.pop()
            rows.append(row)
    return pd.DataFrame(rows)[["Forecasts", "Period", "Months", *HEADERS]]


def write_markdown(table, path):
    lines = ["# Cumulative net return of regime-aware and regime-switching portfolios by period (H=3)", "",
             "Months grouped by the common first-stage HMM labels. Cumulative net return over the "
             "months in each group, not annualized.", "",
             "| " + " | ".join(table.columns) + " |",
             "|---|---|---:|" + "---:|" * len(HEADERS)]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join([row[0], row[1], str(row[2]), *(f"{v:.2f}" for v in row[3:])]) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    root = find_results_root()
    table = build_table(load_monthly(root))
    table.to_csv(root / "regime_period_returns_table.csv", index=False)
    write_markdown(table, root / "regime_period_returns_table.md")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Saved regime_period_returns_table.csv and .md in {root}")


if __name__ == "__main__":
    main()
