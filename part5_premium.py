"""Asset Pricing Question 5"""

import argparse
import csv
import importlib.util
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant


HOUSE_FACTORS = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "Mom"]
WORKBOOK_NAME = "IB9Y8-2026-Group-Project-DATA- (1).xlsx"
MAIN = "SENT_TIMED"
BASE_LAGS = 6
VARIANTS = [
    ("High-sentiment only", "R_high_only"),
    ("Continuous scaling", "R_scaled"),
    ("Full-sample median", "R_fullmedian"),
    ("5 × 5 corners", "R_wide"),
    ("2 × 2 corners", "R_extreme"),
]


def find_construction(workbook):
    here = Path(__file__).resolve().parent
    folders = [here / "AP project", here, here / "part 4", here.parent / "part 4"]
    if workbook is not None:
        folders.insert(0, workbook.parent)
    for folder in folders:
        path = folder / "construct_factor.py"
        if path.is_file():
            return path
    raise FileNotFoundError("Could not find construct_factor.py.")


def load_construction(construction_path):
    spec = importlib.util.spec_from_file_location("construct_factor", construction_path)
    construction = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(construction)
    return construction


def load_inputs(workbook, construction, include_sentiment=False):
    if workbook is None:
        project_workbook = Path(construction.__file__).with_name(WORKBOOK_NAME)
        workbook = project_workbook if project_workbook.is_file() else construction.find_data()
    returns, benchmarks = construction.build(workbook)

    months = pd.period_range("1971-01", "2024-12", freq="M")
    expected_dates = months.year * 100 + months.month
    if not returns.index.equals(expected_dates) or not benchmarks.index.equals(expected_dates):
        raise ValueError("Expected one observation per month from 197101 to 202412.")

    columns = [MAIN, "S_spread", "D_high"] + [series for _, series in VARIANTS]
    if include_sentiment:
        columns += ["SENT_lag", "median_lag"]
    data = returns[columns].join(benchmarks[HOUSE_FACTORS])
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("A factor return, house factor or sentiment state is missing or non-finite.")
    if set(data["D_high"]) != {0, 1}:
        raise ValueError("Expected both low (0) and high (1) sentiment states.")
    return data


def fit_spanning_regression(returns, factors, lags=BASE_LAGS):
    # Each return is a zero-cost long-short spread and needs no RF adjustment.
    model = OLS(returns, add_constant(factors, has_constant="add"), missing="raise")
    return model.fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lags, "kernel": "bartlett", "use_correction": False},
        use_t=True,
    )


def premium_test(returns, factors, lags=BASE_LAGS):
    fit = fit_spanning_regression(returns, factors, lags)
    mean_return = 100 * returns.mean()
    alpha = 100 * fit.params["const"]
    return mean_return, alpha, fit.pvalues["const"]


def table_rows(data):
    factors = data[HOUSE_FACTORS]
    main = data[MAIN]
    rows = [
        ("Main: SENT_TIMED", premium_test(main, factors)),
        ("Untimed spread", premium_test(data["S_spread"], factors)),
        ("Construction robustness", None),
    ]
    rows.extend((label, premium_test(data[column], factors)) for label, column in VARIANTS)

    rows.append(("Temporal robustness", None))
    for first_year, last_year in [(1971, 2005), (2006, 2024), (1971, 1997), (1998, 2024)]:
        sample = data.loc[first_year * 100 + 1 : last_year * 100 + 12]
        rows.append((f"{first_year}–{last_year}", premium_test(sample[MAIN], sample[HOUSE_FACTORS])))

    rows.append(("Methodological robustness", None))
    for lags in (3, 12):
        rows.append((f"Newey–West: {lags} lags", premium_test(main, factors, lags)))

    # Center the state dummy so the intercept is the sample-weighted regime alpha.
    state = data["D_high"] - data["D_high"].mean()
    interactions = factors.mul(state, axis=0).add_suffix("_x_state")
    conditional_factors = pd.concat([factors, state.rename("state"), interactions], axis=1)
    rows.append(("Conditional FF6", premium_test(main, conditional_factors)))
    return rows


def show_and_save_table(rows, path, decimals, csv_path=None):
    title = "Table 2. Premium and robustness tests"
    headings = ("Specification", "Mean return (% pm)", "Alpha (% pm)", "Alpha p-value")
    display_rows = [headings]
    lines = [
        f"# {title}",
        "",
        "| " + " | ".join(headings) + " |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, result in rows:
        if result is None:
            display_rows.append((label, "", "", ""))
            lines.append(f"| **{label}** | | | |")
        else:
            mean, alpha, p_value = (f"{value:.{decimals}f}" for value in result)
            display_rows.append((label, mean, alpha, p_value))
            lines.append(f"| {label} | {mean} | {alpha} | {p_value} |")
    lines.extend([
        "",
        "Notes. Alpha is from OLS on the Fama–French five factors plus momentum. "
        "P-values use two-sided Student t tests with residual degrees of freedom "
        "and Bartlett Newey–West standard errors, with six monthly lags unless "
        "specified and without a small-sample covariance adjustment.",
        "",
        "High-sentiment only includes zero returns in low-sentiment months. "
        "Continuous scaling applies a full-sample exposure normalizer to the lagged "
        "expanding z-scores. The full-sample median is a hindsight comparison. "
        "Conditional FF6 allows both the intercept and all six loadings to vary "
        "by lagged sentiment state and reports the sample-share-weighted alpha.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    if csv_path is not None:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
            csv.writer(csv_file).writerows(display_rows)

    print(f"\n{title}\n")
    for label, mean, alpha, p_value in display_rows:
        print(f"{label:<27}  {mean:>18}  {alpha:>12}  {p_value:>13}".rstrip())


def save_comparison_figure(data, construction, path):
    import matplotlib.pyplot as plt

    factors = data[HOUSE_FACTORS]
    fit = fit_spanning_regression(data[MAIN], factors)
    # The line uses the fitted FF6 contribution, excluding alpha.
    ff6_returns = factors @ fit.params[HOUSE_FACTORS]
    dates = pd.to_datetime(data.index.astype(str), format="%Y%m")

    # Part 4 saves the base figure as it draws it.
    with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
        construction.figure(data, fname=Path(temp) / "base.png", show=False)
    figure = plt.gcf()
    panel_b = figure.axes[1]
    panel_b.plot(dates, 100 * ff6_returns.cumsum(), color="#70549b", lw=1.3,
                 linestyle="--", label="FF6-implied SENT_TIMED")
    panel_b.legend(loc="upper left", fontsize=8, frameon=False)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, nargs="?", help="path to the Excel data workbook")
    parser.add_argument("--part4", type=Path, help="path to construct_factor.py")
    parser.add_argument("--output", type=Path, default=Path("table_2.md"),
                        help="path for the Markdown table (default: table_2.md)")
    parser.add_argument("--csv", type=Path, metavar="PATH", help="also save the table as a CSV")
    parser.add_argument("--figure", type=Path, metavar="PATH",
                        help="save Figure A1 with the fitted FF6 contribution in Panel B")
    parser.add_argument("--decimals", type=int, choices=(2, 3), default=2,
                        help="decimal places for the reported table values (default: 2)")
    args = parser.parse_args()
    output_paths = [path.resolve() for path in (args.output, args.csv, args.figure) if path is not None]
    if len(set(output_paths)) != len(output_paths):
        parser.error("Choose different paths for the table, CSV, and figure.")

    construction = load_construction(args.part4 or find_construction(args.workbook))
    data = load_inputs(args.workbook, construction, include_sentiment=args.figure is not None)
    show_and_save_table(table_rows(data), args.output, args.decimals, args.csv)
    print(f"\nSaved {args.output} using {len(data)} months.")
    if args.csv is not None:
        print(f"Saved {args.csv}.")
    if args.figure is not None:
        save_comparison_figure(data, construction, args.figure)
        print(f"Saved {args.figure}.")


if __name__ == "__main__":
    main()
