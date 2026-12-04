"""Replication helper added for submission packaging; original group scripts unchanged."""
from pathlib import Path
import os
import sys
import subprocess
import runpy
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
DATA = CODE / 'IB9Y8 (2026) Group Project (DATA).xlsx'
OUT = ROOT / 'replicated_results'
OUT.mkdir(exist_ok=True)
os.chdir(CODE)
os.environ['MPLBACKEND'] = 'Agg'

def run(name, *args):
    subprocess.run([sys.executable, str(CODE / name), *map(str, args)], check=True)

# Tables 1 and 2, plus construction diagnostic figure.
run('construct_factor.py', DATA)
run('part5_premium.py', DATA, '--output', OUT/'table_2.md', '--csv', OUT/'table_2.csv', '--figure', OUT/'premium_diagnostic.png')
sf = pd.read_csv(CODE/'sentiment_factor.csv')
sf.to_excel(OUT/'sentiment_factor.xlsx', index=False)
for name in ('construction_summary.csv','sentiment_factor.csv','figure_A1_sent_timed.png'):
    (OUT/name).write_bytes((CODE/name).read_bytes())

# Run original pricing script and reuse its functions and computed results.
sys.argv = [str(CODE/'6. Pricing python.py'), str(DATA), str(OUT/'sentiment_factor.xlsx'), '--output-dir', str(OUT)]
g = runpy.run_path(sys.argv[0], run_name='__main__')
R, F, HOUSE, base = (g[k] for k in ('R','F','HOUSE','base_cols'))
T,N = R.shape
sf = sf.set_index('Date')
F['S_spread'] = sf['S_spread']
two_pass = g['two_pass']
# Additional rows not implemented in the supplied pricing script. Student t
# probabilities use T-1 degrees of freedom, matching the report convention.
rows=[]
def append(label, R_, F_, cols, term, intercept=True, lags=6):
    cov = two_pass.__globals__['nw_cov_of_mean']
    old = cov.__defaults__
    cov.__defaults__ = (lags,)
    try:
        tab, _, _, _ = two_pass(R_, F_, cols, intercept)
    finally:
        cov.__defaults__ = old
    a = tab.loc[term]; n = len(R_)
    rows.append([label,a.lambda_pct_per_month,a.t_FM_NW,2*stats.t.sf(abs(a.t_FM_NW),n-1),a.t_Shanken,2*stats.t.sf(abs(a.t_Shanken),n-1),n,R_.shape[1]])
append('Main: SENT_TIMED',R,F,base,'SENT_TIMED')
for label,term in [('Untimed spread (S_spread)','S_spread'),('High-sentiment only','R_high_only'),('Continuous scaling','R_scaled'),('Full-sample median','R_fullmedian'),('5 x 5 corners','R_wide'),('2 x 2 corners','R_extreme')]:
    append(label,R,F,HOUSE+[term],term)
for a,b in [(1971,2005),(2006,2024),(1971,1997),(1998,2024)]:
    sl=slice(a*100+1,b*100+12)
    append(f'{a}-{b}',R.loc[sl],F.loc[sl],base,'SENT_TIMED')
for lag in (3,12): append(f'Newey-West: {lag} lags',R,F,base,'SENT_TIMED',lags=lag)
append('No intercept',R,F,base,'SENT_TIMED',intercept=False)
append('Without HML',R,F,[c for c in base if c!='HML'],'SENT_TIMED')
append('25 size-BM portfolios',R[g['sbm']],F,base,'SENT_TIMED')
append('30 industry portfolios',R[g['ind']],F,base,'SENT_TIMED')
# Conditional risk-price estimates: full-sample betas, then regress the
# monthly Fama-MacBeth risk prices on the two sentiment-state indicators.
B=g['beta1']; A=np.column_stack([np.ones(N),B]); lam_t=np.linalg.lstsq(A,R.values.T,rcond=None)[0][-1]*100
D=sf.loc[R.index,'D_high'].to_numpy(); state=np.column_stack([D,1-D]); fit=sm.OLS(lam_t,state).fit(cov_type='HAC',cov_kwds={'maxlags':6,'use_correction':True},use_t=True)
for label,c in [('After high sentiment (D_high=1)',[1,0]),('After low sentiment (D_high=0)',[0,1]),('Difference (high - low)',[1,-1])]:
    test=fit.t_test(c)
    rows.append([label,float(np.asarray(test.effect).item()),float(np.asarray(test.tvalue).item()),float(np.asarray(test.pvalue).item()),np.nan,np.nan,T,N])
table4=pd.DataFrame(rows,columns=['spec','lambda','NW_t','NW_p','Shanken_t','Shanken_p','Months','N_assets'])
table4.to_csv(OUT/'table_4_full.csv',index=False)
# Full model fit as reported in Table 3, including the HML and intercept rows.
h,s=g['tab0'],g['tab1']; gh,gs=g['grs_house'],g['grs_sent']
fitrows=[('Cross-sectional R2',g['r20'],g['r21']),('RMSPE (% per month)',g['rm0'],g['rm1']),('Mean absolute alpha (% per month)',gh[2],gs[2]),('GRS F-statistic',gh[0],gs[0]),('GRS p-value',gh[1],gs[1]),('Price of HML risk (% per month)',h.loc['HML','lambda_pct_per_month'],s.loc['HML','lambda_pct_per_month']),('HML Shanken t',h.loc['HML','t_Shanken'],s.loc['HML','t_Shanken']),('Intercept (% per month)',h.loc['const','lambda_pct_per_month'],s.loc['const','lambda_pct_per_month']),('Intercept Shanken t',h.loc['const','t_Shanken'],s.loc['const','t_Shanken'])]
pd.DataFrame(fitrows,columns=['measure','house','with_sent']).to_csv(OUT/'table_3_full.csv',index=False)
# Main-text return and alpha inference (same HAC settings as Part 5).
meanfit=sm.OLS(sf['SENT_TIMED'],np.ones((T,1))).fit(cov_type='HAC',cov_kwds={'maxlags':6,'use_correction':False},use_t=True)
alpha=sm.OLS(sf['SENT_TIMED'],sm.add_constant(F[HOUSE])).fit(cov_type='HAC',cov_kwds={'maxlags':6,'use_correction':False},use_t=True)
print('Main mean return (%):',100*sf['SENT_TIMED'].mean(),'NW p:',meanfit.pvalues.iloc[0])
print('Main alpha (%):',100*alpha.params['const'],'t:',alpha.tvalues['const'],'p:',alpha.pvalues['const'],'95% CI (%):',100*alpha.conf_int().loc['const'].values)
print('All outputs saved in',OUT)
