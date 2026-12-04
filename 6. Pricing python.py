"""Part 6: Is SENT_TIMED exposure priced across the 55 test assets?
"""
import sys, os, glob, subprocess, importlib, argparse
from pathlib import Path

# 0. libraries
NEEDED = [("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("openpyxl", "openpyxl")]

def ensure_libraries():
    missing = []
    for module, pip_name in NEEDED:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(pip_name)
    if not missing:
        return
    print("Missing libraries:", ", ".join(missing), "- trying to install them now...")
    result = subprocess.run([sys.executable, "-m", "pip", "install", "--user", *missing])
    if result.returncode != 0:
        print("\nAutomatic install failed. Python being used:", sys.executable)
        print("Version:", sys.version.split()[0])
        print("Try ONE of these:")
        print("  1) In a terminal:   py -m pip install numpy pandas scipy openpyxl (Windows)")
        print("                      python3 -m pip install numpy pandas scipy openpyxl (Mac/Linux)")
        print("  2) Use Google Colab (nothing to install): see the top of this file.")
        print("  3) Send the error text above to get help.")
        sys.exit(1)
    importlib.invalidate_caches()

ensure_libraries()
import numpy as np
import pandas as pd
from scipy import stats

NW_LAGS = 6

# 1.files
def in_colab():
    return "google.colab" in sys.modules

def find_files():
    parser = argparse.ArgumentParser(
        description="Run Part 6 cross-sectional pricing tests for SENT_TIMED."
    )
    parser.add_argument("data_pos", nargs="?", help="project data workbook")
    parser.add_argument("factor_pos", nargs="?", help="sentiment factor workbook")
    parser.add_argument("--data", dest="data_opt", help="project data workbook (alternative to positional input)")
    parser.add_argument("--factor", dest="factor_opt", help="sentiment factor workbook (alternative to positional input)")
    parser.add_argument("--output-dir", default="results", help="folder for result tables (default: ./results)")
    args = parser.parse_args()

    data = args.data_opt or args.data_pos
    factor = args.factor_opt or args.factor_pos
    here = Path(__file__).resolve().parent
    folders = [Path.cwd(), here, Path.home() / "Downloads", Path.home() / "Desktop"]

    if in_colab() and (not data or not factor):
        from google.colab import files
        print("Upload the project data workbook and sentiment_factor.xlsx.")
        files.upload()
        folders.insert(0, Path.cwd())

    def resolve_file(value, pattern, description):
        if value:
            path = Path(value).expanduser()
            if path.is_file():
                return path.resolve()
            raise FileNotFoundError(f"{description} not found: {path}\nPass its full path with --{pattern}.")
        hits = []
        glob_pattern = "IB9Y8*DATA*.xlsx" if pattern == "data" else "sentiment_factor*.xlsx"
        for folder in folders:
            hits.extend(p for p in folder.glob(glob_pattern) if p.is_file() and p not in hits)
        if not hits:
            raise FileNotFoundError(
                f"Could not find {description}. Put it beside this script or in the current folder, "
                f"or provide --{pattern} \"full path\"."
            )
        if len(hits) > 1:
            raise FileExistsError(
                f"Found multiple {description} files. Choose one explicitly with --{pattern}:\n" +
                "\n".join(str(p) for p in hits)
            )
        return hits[0].resolve()

    data_path = resolve_file(data, "data", "project data workbook")
    factor_path = resolve_file(factor, "factor", "sentiment factor workbook")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return str(data_path), str(factor_path), output_dir

DATA, FACT, OUTPUT_DIR = find_files()
print("Using data file:  ", DATA)
print("Using factor file:", FACT)

# ---------------------------------------------------------------- 2. load and align
bench = pd.read_excel(DATA, sheet_name="Benchmarks").set_index("Date")
assets = pd.read_excel(DATA, sheet_name="Test Assets").set_index("Date")
sf = pd.read_excel(FACT).set_index("Date")
idx = sf.index                                            # 197101 ... 202412
assert idx.isin(bench.index).all() and idx.isin(assets.index).all()

R = assets.loc[idx].sub(bench.loc[idx, "RF"], axis=0)     # EXCESS returns (assets are given gross of RF)
HOUSE = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "Mom"]
F = bench.loc[idx, HOUSE].copy()
for c in ["SENT_TIMED", "R_high_only", "R_scaled", "R_fullmedian", "R_wide", "R_extreme"]:
    F[c] = sf[c]                                          # zero-cost spread: no RF adjustment



# 3. 2-pass regression
def nw_cov_of_mean(x, lags=NW_LAGS):
    """Newey-West covariance matrix of the sample mean of the rows of x."""
    x = x - x.mean(0)
    T = len(x)
    S = x.T @ x / T
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = x[l:].T @ x[:-l] / T
        S += w * (G + G.T)
    return S / T

def two_pass(R, F, cols, intercept=True):
    X = F[cols].values
    T, N = R.shape
    K = len(cols)
    # Pass 1: full-sample betas, one time-series regression per asset
    Z = np.column_stack([np.ones(T), X])
    B = np.linalg.lstsq(Z, R.values, rcond=None)[0]
    beta = B[1:].T                                        # N x K
    # Pass 2: Fama-MacBeth, one cross-sectional regression per month
    A = np.column_stack([np.ones(N), beta]) if intercept else beta
    lam_t = np.array([np.linalg.lstsq(A, R.values[t], rcond=None)[0] for t in range(T)])
    lam = lam_t.mean(0)
    V_fm = nw_cov_of_mean(lam_t)
    # Approximate Shanken (1992) adjustment for estimated betas
    Sf = np.cov(X.T, bias=True).reshape(K, K)
    Sf_aug = np.zeros((A.shape[1], A.shape[1]))
    Sf_aug[-K:, -K:] = Sf
    c = lam[-K:] @ np.linalg.solve(Sf, lam[-K:])
    V_sh = (1 + c) * (V_fm - Sf_aug / T) + Sf_aug / T
    se_fm = np.sqrt(np.diag(V_fm))
    se_sh = np.sqrt(np.clip(np.diag(V_sh), 1e-18, None))
    # Fit to average returns
    mbar = R.values.mean(0)
    fit = A @ lam
    r2 = 1 - ((mbar - fit) ** 2).sum() / ((mbar - mbar.mean()) ** 2).sum()
    rmspe = np.sqrt(((mbar - fit) ** 2).mean()) * 100
    names = (["const"] if intercept else []) + cols
    tab = pd.DataFrame({"lambda_pct_per_month": lam * 100,
                        "t_FM_NW": lam / se_fm, "t_Shanken": lam / se_sh}, index=names)
    return tab, r2, rmspe, beta

def grs(R, X):
    """Gibbons-Ross-Shanken (1989) test; all factors must be traded (they are)."""
    T, N = R.shape
    K = X.shape[1]
    Z = np.column_stack([np.ones(T), X])
    B = np.linalg.lstsq(Z, R, rcond=None)[0]
    E = R - Z @ B
    S = E.T @ E / T
    a = B[0]
    mu = X.mean(0)
    Om = np.cov(X.T, bias=True).reshape(K, K)
    sh2 = mu @ np.linalg.solve(Om, mu)
    Fstat = (T - N - K) / N * (a @ np.linalg.solve(S, a)) / (1 + sh2)
    return Fstat, 1 - stats.f.cdf(Fstat, N, T - N - K), np.abs(a).mean() * 100

# 4. run everything
rows = []
def record(label, factor, R_, F_, cols, intercept=True):
    tab, r2, rmspe, beta = two_pass(R_, F_, cols, intercept)
    r = tab.loc[factor]
    rows.append(dict(spec=label, factor=factor, lambda_pct=r.lambda_pct_per_month,
                     t_FM_NW=r.t_FM_NW, t_Shanken=r.t_Shanken, XS_R2=r2, RMSPE_pct=rmspe,
                     n_assets=R_.shape[1], T=R_.shape[0]))
    return tab, r2, rmspe, beta

pd.set_option("display.width", 200)
print(f"\nT = {len(idx)} months ({idx[0]}-{idx[-1]}), N = {R.shape[1]} test assets\n")

base_cols = HOUSE + ["SENT_TIMED"]
print("=== BASELINE: house model only ===")
tab0, r20, rm0, _ = two_pass(R, F, HOUSE)
print(tab0.round(3).to_string(), f"\nXS R2 = {r20:.3f}, RMSPE = {rm0:.3f}%/mo\n")

print("=== BASELINE: house + SENT_TIMED ===")
tab1, r21, rm1, beta1 = record("Baseline (intercept)", "SENT_TIMED", R, F, base_cols)
print(tab1.round(3).to_string(), f"\nXS R2 = {r21:.3f}, RMSPE = {rm1:.3f}%/mo")
b = beta1[:, -1]
print(f"SENT_TIMED betas across assets: mean {b.mean():.3f}, sd {b.std():.3f}, min {b.min():.3f}, max {b.max():.3f}")
print(f"Traded-factor check: lambda = {tab1.loc['SENT_TIMED','lambda_pct_per_month']:.3f}%/mo "
      f"vs sample mean = {F['SENT_TIMED'].mean()*100:.3f}%/mo\n")

record("No intercept", "SENT_TIMED", R, F, base_cols, intercept=False)
record("Drop HML", "SENT_TIMED", R, F, [c for c in base_cols if c != "HML"])
record("1971-2005", "SENT_TIMED", R.loc[:200512], F.loc[:200512], base_cols)
record("2006-2024", "SENT_TIMED", R.loc[200601:], F.loc[200601:], base_cols)
record("1971-1997", "SENT_TIMED", R.loc[:199712], F.loc[:199712], base_cols)
record("1998-2024", "SENT_TIMED", R.loc[199801:], F.loc[199801:], base_cols)
sbm = [c for c in R.columns if c.startswith("SBM")]
ind = [c for c in R.columns if not c.startswith("SBM")]
record("25 size-BM only", "SENT_TIMED", R[sbm], F, base_cols)
record("30 industries only", "SENT_TIMED", R[ind], F, base_cols)
for v in ["R_high_only", "R_scaled", "R_fullmedian", "R_wide", "R_extreme"]:
    record(f"Factor variant: {v}", v, R, F, HOUSE + [v])

res = pd.DataFrame(rows).set_index("spec")
print("=== SUMMARY: price of SENT_TIMED risk across specifications ===")
print(res.round(3).to_string())
out_name = OUTPUT_DIR / "part6_results.csv"
res.round(4).to_csv(out_name)
print(f"\nSaved {out_name}")

print("\n=== GRS test on the 55 test assets (H0: all alphas = 0) ===")
for nm, cols in (("House", HOUSE), ("House + SENT_TIMED", base_cols)):
    Fs, p, mae = grs(R.values, F[cols].values)
    print(f"{nm:20s} F = {Fs:.3f}, p = {p:.4f}, mean |alpha| = {mae:.3f}%/mo")

# Model comparison table 
# Uses tab0/tab1, r20/r21, and rm0/rm1 calculated above.

grs_house = grs(R.values, F[HOUSE].values)
grs_sent = grs(R.values, F[base_cols].values)

sent_t_nw = tab1.loc["SENT_TIMED", "t_FM_NW"]
sent_t_sh = tab1.loc["SENT_TIMED", "t_Shanken"]

comparison = pd.DataFrame(
    {
        "SENT_TIMED price (%/month)": [np.nan, tab1.loc["SENT_TIMED", "lambda_pct_per_month"]],
        "NW t-stat": [np.nan, sent_t_nw],
        "NW p-value": [np.nan, 2 * stats.norm.sf(abs(sent_t_nw))],
        "Shanken t-stat": [np.nan, sent_t_sh],
        "Shanken p-value": [np.nan, 2 * stats.norm.sf(abs(sent_t_sh))],
        "Cross-sectional R²": [r20, r21],
        "RMSPE (%/month)": [rm0, rm1],
        "GRS F-stat": [grs_house[0], grs_sent[0]],
        "GRS p-value": [grs_house[1], grs_sent[1]],
        "Mean |alpha| (%/month)": [grs_house[2], grs_sent[2]],
    },
    index=["House model: FF5 + momentum",
           "House model + SENT_TIMED"]
)

print("\n=== Main model comparison ===")
print(comparison.to_string(float_format=lambda x: f"{x:.3f}"))

comparison.to_csv(OUTPUT_DIR / "part6_model_comparison_table.csv", index_label="Model")
print("\nSaved part6_model_comparison_table.csv in", OUTPUT_DIR)
