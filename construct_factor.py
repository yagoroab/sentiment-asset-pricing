"""
IB9Y8 Asset Pricing group project - Part 2: Construction
Sentiment-timed characteristic spread factor (SENT_TIMED).

NEEDS TO HAVE THE NEWEST VERSION OF OPENPYXL TO RUN
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Folder containing this script: data is read from here, outputs written here
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = "IB9Y8 (2026) Group Project (DATA).xlsx"   


def find_data():
    """Return the workbook path inside BASE_DIR.

    Uses DATA_FILE if present; otherwise accepts a single workbook whose name
    contains 'DATA' (e.g. a renamed download such as
    'IB9Y8-2026-Group-Project-DATA- 1.xlsx').
    """
    exact = BASE_DIR / DATA_FILE
    if exact.exists():
        return exact
    matches = sorted(p for p in BASE_DIR.glob("*.xlsx")
                     if "DATA" in p.name.upper() and not p.name.startswith("~$"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Put the data workbook in {BASE_DIR} and name it '{DATA_FILE}'. "
        f"Workbooks found: {[p.name for p in matches] or 'none'}")


# Parameters 

PRONE_ME = [1, 2, 3]      
PRONE_OP = [1, 2, 3]      
SAFE_ME = [8, 9, 10]      
SAFE_OP = [8, 9, 10]      
BURN_IN = 60              


def corner(ret, me_list, op_list):
    """Equal-weighted average of the (value-weighted) ME_i x OP_j portfolios."""
    cols = [f"ME{i}_OP{j}" for i in me_list for j in op_list]
    return ret[cols].mean(axis=1)


def build(path):
    ret = pd.read_excel(path, sheet_name="Portfolio Returns").set_index("Date")
    macro = pd.read_excel(path, sheet_name="Macro").set_index("Date")
    bench = pd.read_excel(path, sheet_name="Benchmarks").set_index("Date")

    sent = macro["SENT_ORTH"]

    # 1. Characteristic spread: safe minus prone
    safe = corner(ret, SAFE_ME, SAFE_OP)
    prone = corner(ret, PRONE_ME, PRONE_OP)
    S = safe - prone

    # 2. Sentiment state, known at end of t-1, real-time threshold
    #    m_{t-1} = median of SENT over months 1..t-1 (expanding, no look-ahead
    #    in the threshold; the index itself is still estimated in-sample)
    sent_lag = sent.shift(1)
    med_lag = sent.expanding().median().shift(1)
    D = (sent_lag > med_lag).astype(float)          # 1 = high sentiment
    D[med_lag.index[:BURN_IN]] = np.nan             

    # 3. Main factor: long S after high sentiment, short S after low sentiment
    F = (2 * D - 1) * S

    out = pd.DataFrame({
        "S_spread": S, "safe_leg": safe, "prone_leg": prone,
        "SENT_lag": sent_lag, "median_lag": med_lag, "D_high": D,
        "SENT_TIMED": F,
    })

    # Robustness variants
    # (a) asymmetric: invested only after high sentiment
    out["R_high_only"] = D * S
    # (b) continuous scaling by real-time standardised sentiment
    mu = sent.expanding().mean().shift(1)
    sd = sent.expanding().std().shift(1)
    z = ((sent_lag - mu) / sd).where(D.notna())
    out["R_scaled"] = (z / z.abs().mean()) * S     
    # (c) full-sample median threshold (look-ahead, for comparison)
    D_full = (sent_lag > sent.median()).astype(float).where(D.notna())
    out["R_fullmedian"] = (2 * D_full - 1) * S
    # (d) wider corners: halves of the grid (ME1-5 x OP1-5 vs ME6-10 x OP6-10)
    S_wide = corner(ret, range(6, 11), range(6, 11)) - corner(ret, range(1, 6), range(1, 6))
    out["R_wide"] = (2 * D - 1) * S_wide
    # (e) extreme corners: 2x2
    S_ext = corner(ret, [9, 10], [9, 10]) - corner(ret, [1, 2], [1, 2])
    out["R_extreme"] = (2 * D - 1) * S_ext

    out = out.iloc[BURN_IN:]
    return out, bench.loc[out.index]


def summary(out, bench):
    rows = {}
    for c in ["S_spread", "SENT_TIMED", "R_high_only", "R_scaled",
              "R_fullmedian", "R_wide", "R_extreme"]:
        x = out[c].dropna()
        rows[c] = {
            "mean_%pm": 100 * x.mean(),
            "sd_%pm": 100 * x.std(),
            "t_mean": x.mean() / (x.std() / np.sqrt(len(x))),
            "ann_Sharpe": np.sqrt(12) * x.mean() / x.std(),
            "N": len(x),
        }
    tab = pd.DataFrame(rows).T
    corr = pd.concat([out["SENT_TIMED"], bench.drop(columns="RF")], axis=1).corr()["SENT_TIMED"]
    D = out["D_high"]
    S = out["S_spread"]
    state = pd.Series({
        "share_high_months": D.mean(),
        "regime_switches": int((D.diff().abs() == 1).sum()),
        "mean_S_after_high_%": 100 * S[D == 1].mean(),
        "mean_S_after_low_%": 100 * S[D == 0].mean(),
        "mean_safe_after_high_%": 100 * out["safe_leg"][D == 1].mean(),
        "mean_safe_after_low_%": 100 * out["safe_leg"][D == 0].mean(),
        "mean_prone_after_high_%": 100 * out["prone_leg"][D == 1].mean(),
        "mean_prone_after_low_%": 100 * out["prone_leg"][D == 0].mean(),
    })
    return tab, corr, state


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_data()
    print(f"Reading data from: {path}")
    out, bench = build(path)
    tab, corr, state = summary(out, bench)
    out.to_csv(BASE_DIR / "sentiment_factor.csv")
    tab.to_csv(BASE_DIR / "construction_summary.csv")
    pd.set_option("display.width", 160)
    print(f"Sample: {out.index[0]} - {out.index[-1]}  ({len(out)} months)\n")
    print(tab.round(3), "\n")
    print("Correlation of SENT_TIMED with house factors:\n", corr.round(3), "\n")
    print(state.round(3))


# Figure A1: sentiment state and cumulative factor returns

def figure(out, fname="figure_A1_sent_timed.png", show=True):
    import matplotlib.pyplot as plt

    dates = pd.to_datetime(out.index.astype(str), format="%Y%m")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.4]})

    # Panel A: sentiment signal and high-sentiment months
    high = out["D_high"].values == 1
    ax1.plot(dates, out["SENT_lag"], color="#333333", lw=1, label="SENT_ORTH (t-1)")
    ax1.plot(dates, out["median_lag"], color="#c0392b", lw=1.2, ls="--",
             label="Expanding median (t-1)")
    ax1.fill_between(dates, out["SENT_lag"].min(), out["SENT_lag"].max(),
                     where=high, color="#2e86c1", alpha=0.12, step="mid",
                     label="High-sentiment state")
    ax1.set_ylabel("Index (s.d.)")
    ax1.legend(loc="upper left", fontsize=8, frameon=False)
    ax1.set_title("Panel A: sentiment signal", fontsize=10, loc="left")

    # Panel B: cumulative (summed) returns
    for col, lab, c in [("SENT_TIMED", "SENT_TIMED (main)", "#2e86c1"),
                        ("S_spread", "Untimed spread S", "#7f8c8d"),
                        ("R_high_only", "High-sentiment only", "#e67e22")]:
        ax2.plot(dates, out[col].cumsum() * 100, lw=1.3, label=lab, color=c)
    ax2.axhline(0, color="black", lw=0.6)
    ax2.set_ylabel("Cumulative return (%, summed)")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    ax2.set_title("Panel B: cumulative factor returns, 1971-2024", fontsize=10, loc="left")

    for a in (ax1, ax2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    fig.savefig(BASE_DIR / fname, dpi=200)          # saved in the AP project folder
    print(f"Figure saved to: {BASE_DIR / fname}")
    if show:
        plt.show()                                  # opens a window on screen


if __name__ == "__main__":
    figure(out)