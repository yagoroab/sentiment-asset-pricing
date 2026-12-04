# Investor Sentiment in Asset Pricing (1971–2024)

An empirical test of whether a sentiment-timed factor earns a premium beyond the Fama–French five factors plus momentum.

Group project for **IB9Y8 Asset Pricing**, MSc Finance, Warwick Business School (2026/27).
Team: Yashraj Jhala, Patrick Lambert, Sever Popeia, William Masterson, Yago Roa.

**My contribution:** I built the factor construction (SENT_TIMED from the 3×3 sorted portfolios) and the replication package (`run_replication.py`), and co-wrote the report.

📄 **[Read the full report](Asset%20Pricing%20Final%20Report.pdf)**

![Growth of $1 in SENT_TIMED vs. the untimed spread, 1971–2024](sent_timed_growth.svg)

*Timing the safe-minus-prone spread with lagged sentiment turns a flat strategy ($1 → $0.84) into one that compounds to about $8.9 over 54 years, before costs. Most of that return is explained by HML and RMW exposure (see Key findings).*

## The idea

Baker and Wurgler's (2006) investor sentiment index, orthogonalised on macro indicators, is used to time a long–short factor, **SENT_TIMED**. Small, unprofitable, sentiment-prone firms should underperform after high-sentiment periods and outperform after low-sentiment ones, while large, profitable firms stay comparatively immune. The factor switches between long the safe portfolio / short the sentiment-prone portfolio and the reverse, depending on the sentiment state.

## What we tested

1. **Factor construction**: monthly SENT_TIMED returns from 3×3 sorted portfolios, January 1971 to December 2024.
2. **Premium**: mean return and FF6 alpha (time-series regressions), including sub-sample and structural-break checks.
3. **Pricing**: Fama–MacBeth two-pass cross-sectional regressions with Shanken (1992) corrections across several sets of test assets, GRS tests, lag robustness (3/12 months) and conditional risk prices by sentiment state.

## Key findings

- SENT_TIMED earns a statistically significant raw return of about **0.41% per month** (p ≈ 0.004).
- After controlling for FF6, the alpha falls to about **0.23% per month** and is **not statistically significant** (t ≈ 1.33). Much of the return is explained by exposure to HML and RMW.
- In the cross-section, the estimated price of sentiment risk is positive but not significant, so the evidence that sentiment exposure carries a distinct premium in this sample is inconclusive.

## Repository structure

```
├── README.md
├── Asset Pricing Final Report.pdf           # final report
├── run_replication.py                       # one-command replication of Tables 1–4
├── requirements.txt                         # tested package versions
├── construct_factor.py                      # builds SENT_TIMED (Table 1)
├── part5_premium.py                         # premium / alpha tests (Table 2)
├── 6. Pricing python.py                     # two-pass pricing tests (Tables 3–4)
├── IB9Y8 (2026) Group Project (DATA).xlsx   # course-supplied dataset
└── Table 2.xlsx, part6_tables.xlsx, sentiment_factor.csv   # original group results, for comparison
```

## How to run

Tested with Python 3.13.5.

```bash
python -m pip install -r requirements.txt
python run_replication.py
```

No network access or extra data is needed. Outputs are written to `replicated_results/`:

| Table | File |
|---|---|
| Table 1: factor construction | `replicated_results/construction_summary.csv` |
| Table 2: premium | `replicated_results/table_2.csv` |
| Table 3: pricing | `replicated_results/table_3_full.csv` |
| Table 4: robustness and conditional pricing | `replicated_results/table_4_full.csv` |

The script also prints the main mean-return and alpha inference with confidence intervals, and saves diagnostic plots.

## Replication notes

The original pricing script reports some normal-approximation p-values and lacks explicit rows for the untimed spread, the 3/12-lag robustness checks and the conditional risk prices. `run_replication.py` reuses the original two-pass estimator to compute these: two-sided Student t p-values with T−1 degrees of freedom for unconditional rows, and HAC regressions (six lags, small-sample correction, T−2 residual degrees of freedom) of monthly risk prices on state indicators for conditional rows. It matches every numeric cell of the original Table 4 at reported precision. Significance stars and display formatting appear only in the PDF.

The script that drew the schematic portfolio grid (Figure 1 in the report) is not included; that figure is illustrative and not a regression output.

## Tech

Python · pandas · NumPy · SciPy · statsmodels · matplotlib · openpyxl
