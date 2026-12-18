# ====================================================================
#  REPLICATION CODE (PYTHON), COMPLETE PROGRAM IN ONE FILE
#
#  Paper   : Does ESG Protect Banks When It Matters Most? Explainable
#            Machine Learning Evidence on Tail Risk
#  Authors : Mohammad Bani Hani, Murad Mohammed Abdelhafez Mujahed,
#            Ali Mohsin Ba Awain, Rafat Al-Batayneh, Saed Adnan Mustafa
#  Journal : Humanities and Social Sciences Communications
#  Contact : mbanihani089@gmail.com
#  Version : December 2026
#
# ====================================================================
#  DATA AVAILABILITY AND SHARING POLICY
# ====================================================================
#
#  This file contains code only. It does not contain, and the authors
#  do not distribute, any of the proprietary data used in the paper.
#
#  1. Compustat North America (S&P Global) and the CRSP daily stock
#     and index files (Center for Research in Security Prices) were
#     obtained through Wharton Research Data Services (WRDS).
#  2. ESG scores, board and pay items were obtained from Refinitiv
#     (LSEG) ESG.
#  3. These data were obtained under RMIT University's institutional
#     subscriptions during the first author's doctoral candidature
#     (Bani Hani 2025, https://doi.org/10.25439/RMT.28578674).
#
#  The licence agreements for these databases do not permit the
#  authors to share the raw data, or extracts of them, with third
#  parties, including journal editors and reviewers. For this reason
#  the raw data and the analysis files built from them are not
#  included in the supplementary files. Researchers with a
#  subscription to WRDS and LSEG can obtain the same data directly
#  from these providers, rebuild the analysis files with the SAS
#  program (ESG_Banks_Replication_Code.sas) and then run this file.
#
#  The daily risk-free rate comes from the Fama-French daily factor
#  file in the Kenneth R. French Data Library, which is publicly
#  available.
#
#  Shared with the paper: the SAS program, this Python program and a
#  README file.
#
#  Acknowledgement required by the data providers:
#  Wharton Research Data Services (WRDS) was used in preparing this
#  paper. Results are calculated based on data from CRSP, Center for
#  Research in Security Prices (CRSP), The University of Chicago
#  Booth School of Business.
#
# ====================================================================
#  SOFTWARE
# ====================================================================
#
#  Python 3.13, tested with these package versions
#  (pip install pandas==3.0.5 numpy==2.5.3 scikit-learn==1.9.1
#   xgboost==3.4.1 shap==0.54.1 statsmodels==0.15.0 linearmodels==7.1
#   scipy==1.18.1 matplotlib==3.11.2 openpyxl==3.1.5)
#
# ====================================================================
#  INPUT AND OUTPUT
# ====================================================================
#
#  Input : bank_m1.csv, bank_esg.csv and crisis_returns.csv, written
#          by the SAS program to ROOT\analysis.
#  Output: all tables, figures and numbers of the paper, written to
#          ROOT\analysis\results (results_tables.xlsx has one sheet
#          per table).
#
# ====================================================================
#  HOW TO RUN
# ====================================================================
#
#  1. Run the SAS program first.
#  2. Set DATA_FOLDER below to the folder that holds the three CSV
#     files (ROOT\analysis).
#  3. Run:   python ESG_Banks_Replication_Code.py
#     Run time is about 3 to 4 hours on two cores. A single step can
#     be run on its own, for example:  python ESG_Banks_Replication_Code.py panel
#
#  All random elements use fixed seeds (XGBoost and the random forest
#  42, the SHAP bootstrap 2026, matching and regime bootstraps 7 and
#  11), so the results are reproducible up to small differences across
#  library versions and operating systems.
#
# ====================================================================
#  CONTENTS (each part starts with a line "MODULE: <name>.py")
# ====================================================================
#
#  common.py        settings, feature sets, data loading, relative risk
#  ml.py            cross-fitted OLS, elastic net, random forest and
#                   XGBoost; SHAP values
#  panel.py         panel regressions, bank and year fixed effects (Table 7)
#  boot.py          bank-clustered bootstrap of SHAP importance
#  report.py        Tables 4 and 5, Figures 2 to 6, numbers.json
#  outliers.py      robustness to outliers (Table 11)
#  robust2.py       timing, reverse causality, selection, size (Table 12)
#  robust3.py       equivalence tests, alternative ESG measures,
#                   matching and power simulation (Tables 13 and 15)
#  event.py         crisis-window returns (Table 6)
#  robust_new.py    failed and acquired banks; numeric scores only
#  mechanism.py     tests of the competing views (Table 8)
#  sample_tests.py  start year, minimum history, balanced panels (Table 16)
#  tables.py        collects all results in results_tables.xlsx
#
#  The parts are kept exactly as they were used for the paper. The
#  short loader below makes them work as one program: each part is
#  run in the order of the paper, in its own namespace, as if it were
#  a separate script.
# ====================================================================
"""Replication code (Python) for 'Does ESG Protect Banks When It Matters Most?'."""

import importlib.abc
import importlib.util
import os
import re
import sys

# ---- Setting: folder with bank_m1.csv, bank_esg.csv, crisis_returns.csv ----
DATA_FOLDER = r"C:\ESG_banks_data\analysis"   # <<< CHANGE THIS (ROOT\analysis)

os.environ.setdefault("BANK_DATA_DIR", DATA_FOLDER)

# Order of the steps (script and its arguments), as used for the paper
STEPS = [
    ("ml", []),               # cross-fitted models and SHAP values
    ("panel", []),            # panel regressions
    ("boot", ["200", "M2"]),  # bank-clustered bootstrap of SHAP importance
    ("report", []),           # tables, figures, numbers.json
    ("outliers", []),         # robustness to outliers
    ("robust2", []),          # timing, reverse causality, selection, size
    ("robust3", ["tost"]),    # equivalence tests
    ("robust3", ["alt"]),     # alternative ESG measures
    ("robust3", ["psm"]),     # matched comparison
    ("robust3", ["sim"]),     # power simulation
    ("event", []),            # crisis-window returns
    ("robust_new", []),       # failed banks, numeric scores only
    ("mechanism", []),        # tests of the competing views
    ("sample_tests", []),     # sample composition
    ("tables", []),           # results_tables.xlsx
]

# ---- Loader: reads the parts of this file and runs them as modules ----
THIS_FILE = os.path.abspath(__file__)
with open(THIS_FILE, encoding="utf-8") as _f:
    _SOURCE = _f.read()
_MARK = re.compile(r"^# =+ MODULE: (\w+)\.py =+$", re.M)
_PARTS = {}
_hits = list(_MARK.finditer(_SOURCE))
for _i, _m in enumerate(_hits):
    _end = _hits[_i + 1].start() if _i + 1 < len(_hits) else len(_SOURCE)
    _line0 = _SOURCE.count("\n", 0, _m.end())
    # pad with blank lines so that error messages show the line in this file
    _PARTS[_m.group(1)] = "\n" * _line0 + _SOURCE[_m.end():_end]


class _PartLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Lets 'import ml' or 'from common import *' find the parts below."""

    def find_spec(self, name, path=None, target=None):
        if name in _PARTS:
            return importlib.util.spec_from_loader(name, self, origin=THIS_FILE)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = THIS_FILE
        exec(compile(_PARTS[module.__name__], THIS_FILE, "exec"), module.__dict__)


def run_step(name, args):
    """Run one part as a script, with a fresh copy of the shared modules."""
    for mod in list(_PARTS):
        sys.modules.pop(mod, None)
    sys.argv = [name + ".py"] + list(args)
    namespace = {"__name__": "__main__", "__file__": THIS_FILE}
    exec(compile(_PARTS[name], THIS_FILE, "exec"), namespace)


def main(selected):
    sys.meta_path.insert(0, _PartLoader())
    home = os.getcwd()
    for name, args in STEPS:
        if selected and name not in selected:
            continue
        print(">>> running", name + ".py", " ".join(args), flush=True)
        os.chdir(home)
        run_step(name, args)
    print("All steps finished.")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
    sys.exit(0)

# Everything below is read by the loader above; Python does not run it
# directly. Each part is one of the original scripts, unchanged.


# ==================================================================== MODULE: common.py ====================================================================
"""Shared set-up for the ESG and bank tail-risk analysis.

Paths
-----
BANK_DATA_DIR  folder with bank_esg.csv, bank_m1.csv and crisis_returns.csv
               (written by the SAS programs; default: two folders up)
BANK_OUT_DIR   folder for all results (default: BANK_DATA_DIR/results)
INCLUDE_SHORT  1 = keep the last trading year of banks that stop trading
               (short_window_1y = 1); default 0 reproduces the main results
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('BANK_DATA_DIR', os.path.abspath(os.path.join(HERE, '..', '..')))
OUT_DIR = os.environ.get('BANK_OUT_DIR', os.path.join(DATA_DIR, 'results'))
INCLUDE_SHORT = os.environ.get('INCLUDE_SHORT', '0') == '1'
os.makedirs(OUT_DIR, exist_ok=True)
os.chdir(OUT_DIR)          # every script writes its output here

CAMELS = {
    'Capital': ['eq_ta_w', 'intang_ta_w'],
    'Asset quality': ['llp_w', 'reserve_ratio_w', 'npl_w', 'coverage_w', 'nco_ratio_w', 'oreo_ta_w'],
    'Management': ['cir_w', 'nonint_exp_ta_w', 'staff_share_w'],
    'Earnings': ['roa_w', 'nim_w', 'cost_of_funds_w', 'nonint_share_w', 'payout_w'],
    'Liquidity and funding': ['liqa_w', 'ltd_w', 'wholesale_w', 'loan_growth_w', 'mtb_w'],
}
MARKET = ['log_mcap_t', 'beta_1y_t', 'beta_down_1y_t', 'es5_loss_1y_t',
          'semidev_ann_1y_t', 'idio_vol_ann_1y_t', 'ncskew_t']
PILLARS = ['env', 'soc', 'gov', 'controv_rev']
BOARD = ['board_size', 'board_indep', 'board_female', 'board_skills', 'board_tenure',
         'ceo_duality', 'board_attend', 'staggered', 'pay_longterm', 'pay_esg']

FUND = [v for g in CAMELS.values() for v in g]
M1 = FUND + MARKET
M2 = M1 + PILLARS
M3 = M1 + ['env', 'soc', 'controv_rev'] + BOARD
SPECS = {'M1': M1, 'M2': M2, 'M3': M3}

GROUP = {v: g for g, vs in CAMELS.items() for v in vs}
GROUP.update({v: 'Market risk (t)' for v in MARKET})
GROUP.update({'env': 'Environmental', 'soc': 'Social', 'gov': 'Governance pillar',
              'controv_rev': 'Controversies'})
GROUP.update({v: 'Board and pay' for v in BOARD})

LABEL = {
    'eq_ta_w': 'Equity / assets', 'intang_ta_w': 'Intangibles / assets',
    'llp_w': 'Provision / loans', 'reserve_ratio_w': 'Allowance / loans',
    'npl_w': 'Nonperforming assets / loans', 'coverage_w': 'Reserve coverage',
    'nco_ratio_w': 'Net charge-offs', 'oreo_ta_w': 'OREO / assets',
    'cir_w': 'Cost-to-income', 'nonint_exp_ta_w': 'Non-interest expense / assets',
    'staff_share_w': 'Staff cost share', 'roa_w': 'ROA', 'nim_w': 'Net interest margin',
    'cost_of_funds_w': 'Cost of funds', 'nonint_share_w': 'Non-interest income share',
    'payout_w': 'Payout ratio', 'liqa_w': 'Liquid assets / assets',
    'ltd_w': 'Loans / deposits', 'wholesale_w': 'Wholesale funding',
    'loan_growth_w': 'Loan growth', 'mtb_w': 'Market-to-book',
    'log_mcap_t': 'Log market cap', 'beta_1y_t': 'CAPM beta (t)',
    'beta_down_1y_t': 'Downside beta (t)', 'es5_loss_1y_t': 'Expected shortfall (t)',
    'semidev_ann_1y_t': 'Semi-deviation (t)', 'idio_vol_ann_1y_t': 'Idiosyncratic vol. (t)',
    'ncskew_t': 'NCSKEW (t)', 'env': 'Environmental pillar', 'soc': 'Social pillar',
    'gov': 'Governance pillar', 'controv_rev': 'Controversies (reversed)',
    'board_size': 'Board size', 'board_indep': 'Board independence',
    'board_female': 'Women on board', 'board_skills': 'Board expertise',
    'board_tenure': 'Board tenure', 'ceo_duality': 'CEO duality',
    'board_attend': 'Board attendance', 'staggered': 'Staggered board',
    'pay_longterm': 'Long-term pay', 'pay_esg': 'ESG-linked pay',
}

CRISIS = [2008, 2009, 2020, 2023]
TARGETS = ['es5_loss_1y', 'semidev_ann_1y', 'var5_loss_1y', 'beta_down_1y',
           'ncskew', 'duvol', 'es5_loss_3y']

# Cross-fitting blocks by target year: roughly equal-sized for the ESG sample
BLOCKS_ESG = [(2003, 2016), (2017, 2018), (2019, 2020), (2021, 2022), (2023, 2024)]
BLOCKS_FULL = [(2003, 2007), (2008, 2011), (2012, 2015), (2016, 2019), (2020, 2024)]


def winsor(df, cols, lo=0.01, hi=0.99):
    out = df.copy()
    for c in cols:
        if out[c].nunique() > 2:
            a, b = out[c].quantile([lo, hi])
            out[c] = out[c].clip(a, b)
    return out


def read(path, include_short=None):
    """Read a CSV from DATA_DIR; drop short-window rows unless requested."""
    d = pd.read_csv(os.path.join(DATA_DIR, path))
    inc = INCLUDE_SHORT if include_short is None else include_short
    if 'short_window_1y' in d and not inc:
        d = d[d['short_window_1y'].fillna(0) == 0].reset_index(drop=True)
    return d


def load(path, include_short=None):
    return prepare(read(path, include_short))


def prepare(d):
    """Winsorize features and build relative (year-demeaned) risk measures."""
    d = d.copy()
    d['crisis'] = d['risk_year'].isin(CRISIS).astype(int)
    feats = sorted(set(M3 + PILLARS))
    d = winsor(d, [c for c in feats if c in d])
    # Relative risk. Positive loss measures: log difference from the cross-sectional
    # mean of the same year. Signed measures (betas, skewness): difference from the mean.
    LOGT = ['es5_loss_1y', 'semidev_ann_1y', 'var5_loss_1y', 'es5_loss_3y']
    for y in TARGETS:
        v = np.log(d[y]) if y in LOGT else d[y]
        d[y + '_rel'] = v - v.groupby(d['risk_year']).transform('mean')
    # Market risk in year t, relative to the cross-section of year t
    for x in MARKET:
        v = np.log(d[x]) if x in ('es5_loss_1y_t', 'semidev_ann_1y_t', 'idio_vol_ann_1y_t') else d[x]
        d[x] = v - v.groupby(d['fyear']).transform('mean')
    return d


# ==================================================================== MODULE: ml.py ====================================================================
"""Cross-fitted prediction models and SHAP values."""
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import *

warnings.filterwarnings('ignore')
SEED = 42
GRID = [dict(max_depth=d, eta=e, min_child_weight=w)
        for d in (2, 3, 4) for e in (0.02, 0.05) for w in (5, 20)]
BASE = dict(objective='reg:squarederror', subsample=0.7, colsample_bytree=0.7,
            reg_lambda=1.0, nthread=2, seed=SEED, verbosity=0)


def tune_xgb(X, y, groups):
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    dtr = xgb.DMatrix(X, label=y)
    best = None
    for g in GRID:
        p = {**BASE, **g}
        cv = xgb.cv(p, dtr, num_boost_round=2000, folds=folds,
                    early_stopping_rounds=100, metrics='rmse', seed=SEED)
        score = cv['test-rmse-mean'].iloc[-1]
        if best is None or score < best[0]:
            best = (score, p, len(cv))
    return best[1], best[2]


def fit_xgb(X, y, p, n):
    return xgb.train(p, xgb.DMatrix(X, label=y), num_boost_round=n)


def cross_fit(d, feats, target, blocks, models=('OLS', 'ENet', 'RF', 'XGB'),
              shap_on=True, expanding=False, required=None):
    """Return out-of-fold predictions, SHAP values and tuned parameters."""
    d = d.dropna(subset=(required or feats) + [target]).reset_index(drop=True)
    pred = pd.DataFrame(index=d.index, columns=list(models) + ['train_mean'], dtype=float)
    sv = np.full((len(d), len(feats)), np.nan)
    params = {}
    for lo, hi in blocks:
        te = d.risk_year.between(lo, hi)
        tr = (d.risk_year < lo) if expanding else ~te
        Xtr, ytr, Xte = d.loc[tr, feats], d.loc[tr, target], d.loc[te, feats]
        if te.sum() == 0 or tr.sum() < 50:
            continue
        g = d.loc[tr, 'gvkey']
        pred.loc[te, 'train_mean'] = ytr.mean()
        if 'OLS' in models:
            m = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
            pred.loc[te, 'OLS'] = m.predict(Xte)
        if 'ENet' in models:
            cvf = list(GroupKFold(5).split(Xtr, ytr, g))
            m = make_pipeline(StandardScaler(), ElasticNetCV(
                l1_ratio=[.1, .5, .9, 1], cv=cvf, max_iter=20000, random_state=SEED)).fit(Xtr, ytr)
            pred.loc[te, 'ENet'] = m.predict(Xte)
        if 'RF' in models:
            m = RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features=0.33,
                                      n_jobs=2, random_state=SEED).fit(Xtr, ytr)
            pred.loc[te, 'RF'] = m.predict(Xte)
        if 'XGB' in models:
            p, n = tune_xgb(Xtr.values, ytr.values, g.values)
            params[(lo, hi)] = (p, n)
            bst = fit_xgb(Xtr.values, ytr.values, p, n)
            pred.loc[te, 'XGB'] = bst.predict(xgb.DMatrix(Xte.values))
            if shap_on:
                sv[te.values] = shap.TreeExplainer(bst).shap_values(Xte.values)
    keep = pred['train_mean'].notna()
    return dict(data=d[keep].reset_index(drop=True), pred=pred[keep].reset_index(drop=True),
                shap=sv[keep.values], feats=feats, target=target, params=params)


def metrics(y, p, base):
    e, e0 = y - p, y - base
    return dict(R2oos=1 - (e ** 2).sum() / (e0 ** 2).sum(), RMSE=np.sqrt((e ** 2).mean()),
                MAE=e.abs().mean(), N=len(y))


def dm_test(y, pa, pb, cluster):
    """Diebold-Mariano type test: squared-error loss differential, SEs clustered by year."""
    dl = (y - pa) ** 2 - (y - pb) ** 2
    r = sm.OLS(dl.values, np.ones(len(dl))).fit(cov_type='cluster',
                                                 cov_kwds={'groups': cluster.values})
    return r.params[0], r.tvalues[0], r.pvalues[0]


if __name__ == '__main__':
    esg = load('bank_esg.csv')
    full = load('bank_m1.csv')
    for d in (esg, full):
        d['es5_loss_1y_pct'] = d['es5_loss_1y'] * 100
    out = {}
    T = 'es5_loss_1y_rel'

    print('Main: ESG sample, relative ES', flush=True)
    for s in ('M1', 'M2', 'M3'):
        out[('esg', s, T)] = cross_fit(esg, SPECS[s], T, BLOCKS_ESG)
        print(' done', s, flush=True)

    print('Full sample M1', flush=True)
    out[('full', 'M1', T)] = cross_fit(full, M1, T, BLOCKS_FULL, shap_on=False)

    print('Level target', flush=True)
    for s in ('M1', 'M2'):
        out[('esg', s, 'es5_loss_1y_pct')] = cross_fit(esg, SPECS[s], 'es5_loss_1y_pct',
                                                       BLOCKS_ESG, models=('XGB',), shap_on=False)

    print('Alternative targets', flush=True)
    for y in ['semidev_ann_1y', 'var5_loss_1y', 'beta_down_1y', 'ncskew', 'duvol', 'es5_loss_3y']:
        for s in ('M1', 'M2', 'M3'):
            out[('esg', s, y + '_rel')] = cross_fit(esg, SPECS[s], y + '_rel', BLOCKS_ESG,
                                                     models=('XGB',), shap_on=(s != 'M1'))
        print(' done', y, flush=True)

    print('Expanding window', flush=True)
    exp_blocks = [(y, y) for y in range(2017, 2025)]
    for s in ('M1', 'M2', 'M3'):
        out[('exp', s, T)] = cross_fit(esg, SPECS[s], T, exp_blocks, models=('XGB',),
                                       shap_on=(s != 'M1'), expanding=True)

    print('Missing-data sample', flush=True)
    miss = full[full.esg.notna()].copy()
    for s in ('M1', 'M3'):
        out[('miss', s, T)] = cross_fit(miss, SPECS[s], T, BLOCKS_ESG, models=('XGB',),
                                        shap_on=(s == 'M3'),
                                        required=SPECS['M1'] + ['env', 'soc', 'controv_rev'])

    pickle.dump(out, open('ml_results.pkl', 'wb'))
    print('saved')


# ==================================================================== MODULE: panel.py ====================================================================
"""Panel regressions with bank and year fixed effects."""
import pickle

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

from common import *

d = load('bank_esg.csv')
d['y'] = 100 * np.log(d['es5_loss_1y'])         # coefficients in percent
Z = ['esg', 'env', 'soc', 'gov', 'controv_rev'] + BOARD
for v in Z:                                      # per one standard deviation
    d[v + '_z'] = (d[v] - d[v].mean()) / d[v].std()
CTRL = FUND + MARKET


def est(xvars, inter=(), data=d, y='y', entity=True):
    df = data.copy()
    cols = [v + '_z' for v in xvars]
    for v in inter:
        df[v + '_zxc'] = df[v + '_z'] * df['crisis']
        cols.append(v + '_zxc')
    df = df.set_index(['gvkey', 'risk_year'])
    m = PanelOLS(df[y], df[cols + CTRL], entity_effects=entity, time_effects=True,
                 drop_absorbed=True)
    r = m.fit(cov_type='clustered', cluster_entity=True)
    return r


specs = {
    '(1)': (['esg'], []),
    '(2)': (['esg'], ['esg']),
    '(3)': (['env', 'soc', 'gov', 'controv_rev'], []),
    '(4)': (['env', 'soc', 'gov', 'controv_rev'], ['env', 'soc', 'gov', 'controv_rev']),
    '(5)': (['env', 'soc', 'controv_rev'] + BOARD, []),
}
res = {k: est(*v) for k, v in specs.items()}
res_noFE = {k: est(*v, entity=False) for k, v in specs.items()}

# Alternative dependent variables for column (3)
alt = {}
for y in ['semidev_ann_1y', 'var5_loss_1y', 'ncskew', 'duvol']:
    d['y_' + y] = 100 * np.log(d[y]) if y in ('semidev_ann_1y', 'var5_loss_1y') else d[y]
    alt[y] = est(['env', 'soc', 'gov', 'controv_rev'], [], y='y_' + y)

out = {}
for name, rr in (('fe', res), ('nofe', res_noFE), ('alt', alt)):
    out[name] = {k: dict(params=r.params, se=r.std_errors, p=r.pvalues, nobs=r.nobs,
                         r2w=r.rsquared_within, r2=r.rsquared, entities=r.entity_info['total'])
                 for k, r in rr.items()}
pickle.dump(out, open('panel_results.pkl', 'wb'))

for k, r in res.items():
    keep = [c for c in r.params.index if c.endswith('_z') or c.endswith('_zxc')]
    print(k, r.nobs, round(r.rsquared_within, 3))
    print(pd.DataFrame({'b': r.params[keep], 'se': r.std_errors[keep], 'p': r.pvalues[keep]}).round(3))
print('--- year FE only')
for k, r in res_noFE.items():
    keep = [c for c in r.params.index if c.endswith('_z') or c.endswith('_zxc')]
    print(k, pd.DataFrame({'b': r.params[keep], 'p': r.pvalues[keep]}).round(3).T.to_string())
print('--- alt')
for k, r in alt.items():
    keep = [c for c in r.params.index if c.endswith('_z')]
    print(k, pd.DataFrame({'b': r.params[keep], 'p': r.pvalues[keep]}).round(3).T.to_string())


# ==================================================================== MODULE: boot.py ====================================================================
"""Bank-clustered bootstrap of the cross-fitted XGBoost model (refits with the tuned
parameters of each block) to obtain confidence intervals for mean |SHAP| values."""
import pickle
import sys

import numpy as np
import shap
import xgboost as xgb

from common import *

B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
spec = sys.argv[2] if len(sys.argv) > 2 else 'M2'
T = 'es5_loss_1y_rel'
res = pickle.load(open('ml_results.pkl', 'rb'))[('esg', spec, T)]
d, feats, params = res['data'], res['feats'], res['params']
rng = np.random.default_rng(2026)
banks = d.gvkey.unique()
idx_by_bank = {b: np.where(d.gvkey.values == b)[0] for b in banks}
X, y = d[feats].values, d[T].values
imp = np.zeros((B, len(feats)))
for b in range(B):
    draw = rng.choice(banks, size=len(banks), replace=True)
    rows = np.concatenate([idx_by_bank[k] for k in draw])
    sv = np.zeros((len(d), len(feats)))
    for (lo, hi), (p, n) in params.items():
        te = d.risk_year.between(lo, hi).values
        tr = rows[~te[rows]]
        bst = xgb.train(p, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=n)
        sv[te] = shap.TreeExplainer(bst).shap_values(X[te])
    imp[b] = np.abs(sv).mean(0)
    if b % 20 == 0:
        print(b, flush=True)
pickle.dump(dict(feats=feats, imp=imp), open(f'boot_{spec}.pkl', 'wb'))
print('saved')


# ==================================================================== MODULE: report.py ====================================================================
"""Tables, figures and numbers for the paper."""
import json
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from common import *
from ml import metrics, dm_test

BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#222222', '#8a8a85'
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})
FIG = 'figs/'
import os
os.makedirs(FIG, exist_ok=True)

R = pickle.load(open('ml_results.pkl', 'rb'))
P = pickle.load(open('panel_results.pkl', 'rb'))
T = 'es5_loss_1y_rel'
N = {}                                                   # numbers for the text

# ---------- Table 3: predictive performance ----------
perf = {}
for s in ('M1', 'M2', 'M3'):
    r = R[('esg', s, T)]
    y, p = r['data'][T], r['pred']
    for m in ('OLS', 'ENet', 'RF', 'XGB'):
        perf[(s, m)] = metrics(y, p[m], p['train_mean'])
rf = R[('full', 'M1', T)]
for m in ('OLS', 'ENet', 'RF', 'XGB'):
    perf[('Full', m)] = metrics(rf['data'][T], rf['pred'][m], rf['pred']['train_mean'])
dm = {}
for s in ('M1', 'M2', 'M3'):
    r = R[('esg', s, T)]
    dm[('XGB_vs_OLS', s)] = dm_test(r['data'][T], r['pred']['OLS'], r['pred']['XGB'], r['data'].risk_year)
for s in ('M2', 'M3'):
    a, b = R[('esg', 'M1', T)], R[('esg', s, T)]
    assert (a['data'].gvkey.values == b['data'].gvkey.values).all()
    for m in ('XGB', 'RF', 'ENet'):
        dm[(f'{s}_vs_M1', m)] = dm_test(a['data'][T], a['pred'][m], b['pred'][m], a['data'].risk_year)
N['perf'] = {f'{k[0]}_{k[1]}': v for k, v in perf.items()}
N['dm'] = {f'{k[0]}_{k[1]}': dict(diff=v[0], t=v[1], p=v[2]) for k, v in dm.items()}

# level target and other designs
for key, lab in ((('esg', 'M1', 'es5_loss_1y_pct'), 'level_M1'), (('esg', 'M2', 'es5_loss_1y_pct'), 'level_M2'),
                 (('exp', 'M1', T), 'exp_M1'), (('exp', 'M2', T), 'exp_M2'), (('exp', 'M3', T), 'exp_M3'),
                 (('miss', 'M1', T), 'miss_M1'), (('miss', 'M3', T), 'miss_M3')):
    r = R[key]
    N[lab] = metrics(r['data'][r['target']], r['pred']['XGB'], r['pred']['train_mean'])
for a, b in (('exp', 'M2'), ('exp', 'M3'), ('miss', 'M3')):
    ra, rb = R[(a, 'M1', T)], R[(a, b, T)]
    m = ra['data'][['gvkey', 'fyear']].merge(rb['data'][['gvkey', 'fyear']].reset_index(), how='left')
    if len(ra['data']) == len(rb['data']):
        N[f'dm_{a}_{b}'] = dict(zip(['diff', 't', 'p'], dm_test(ra['data'][T], ra['pred']['XGB'], rb['pred']['XGB'], ra['data'].risk_year)))

# ---------- SHAP: global importance ----------
def shap_df(key):
    r = R[key]
    return pd.DataFrame(r['shap'], columns=r['feats']), r['data']

S2, D2 = shap_df(('esg', 'M2', T))
S3, D3 = shap_df(('esg', 'M3', T))
imp2 = S2.abs().mean().sort_values(ascending=False)
imp3 = S3.abs().mean().sort_values(ascending=False)
N['imp_M2'] = (imp2 * 100).round(3).to_dict()
N['imp_M3'] = (imp3 * 100).round(3).to_dict()
N['rank_M2'] = {k: i + 1 for i, k in enumerate(imp2.index)}
N['rank_M3'] = {k: i + 1 for i, k in enumerate(imp3.index)}
grp2 = S2.abs().T.groupby(lambda c: GROUP[c]).sum().T.mean().sort_values(ascending=False)
grp3 = S3.abs().T.groupby(lambda c: GROUP[c]).sum().T.mean().sort_values(ascending=False)
N['grp_M2'] = (grp2 / grp2.sum() * 100).round(1).to_dict()
N['grp_M3'] = (grp3 / grp3.sum() * 100).round(1).to_dict()

# sign: Spearman correlation between feature value and its SHAP value
def signs(S, D):
    return {c: S[c].corr(D[c], method='spearman') for c in S.columns}
N['sign_M2'] = {k: round(v, 2) for k, v in signs(S2, D2).items()}
N['sign_M3'] = {k: round(v, 2) for k, v in signs(S3, D3).items()}

# bootstrap CIs
for s in ('M2', 'M3'):
    try:
        b = pickle.load(open(f'boot_{s}.pkl', 'rb'))
        lo, hi = np.percentile(b['imp'], [2.5, 97.5], axis=0) * 100
        N[f'boot_{s}'] = {f: (round(l, 3), round(h, 3)) for f, l, h in zip(b['feats'], lo, hi)}
        N[f'boot_{s}_B'] = len(b['imp'])
    except FileNotFoundError:
        pass

# Figure 2: beeswarm (M3) with readable names
Xd = D3[S3.columns].copy()
Xd.columns = [LABEL[c] for c in Xd.columns]
plt.figure()
shap.summary_plot(S3.values * 100, Xd, max_display=20, show=False, plot_size=(6.3, 6.2),
                  color_bar_label='Feature value')
plt.xlabel('SHAP value (contribution to relative expected shortfall, %)')
plt.tight_layout()
plt.savefig(FIG + 'shap_beeswarm.pdf', bbox_inches='tight')
plt.savefig(FIG + 'shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close('all')

# Figure 3: grouped importance M2 vs M3
fig, ax = plt.subplots(figsize=(6.3, 3.3))
groups = list(grp3.index)
for g in grp2.index:
    if g not in groups:
        groups.append(g)
yy = np.arange(len(groups))[::-1]
v2 = [grp2.get(g, np.nan) / grp2.sum() * 100 for g in groups]
v3 = [grp3.get(g, np.nan) / grp3.sum() * 100 for g in groups]
ax.barh(yy + 0.2, v2, height=0.36, color=BLUE, label='M2 (pillars)')
ax.barh(yy - 0.2, v3, height=0.36, color=ORANGE, label='M3 (board and pay items)')
ax.set_yticks(yy, groups)
ax.set_xlabel('Share of total mean |SHAP| (%)')
ax.legend(frameon=False, loc='lower right')
ax.grid(axis='x', color='#e6e6e3', lw=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(FIG + 'shap_groups.pdf')
plt.savefig(FIG + 'shap_groups.png', dpi=150)
plt.close()

# Figure 4: dependence plots
dep = [('env', S2, D2), ('soc', S2, D2), ('gov', S2, D2),
       ('controv_rev', S2, D2), ('board_indep', S3, D3), ('board_female', S3, D3)]
fig, axs = plt.subplots(2, 3, figsize=(6.5, 4.3), sharey=True)
for ax, (f, S, D) in zip(axs.flat, dep):
    c = D['crisis'] == 1
    ax.scatter(D.loc[~c, f], S.loc[~c, f] * 100, s=6, color=BLUE, alpha=0.45, lw=0, label='Normal years')
    ax.scatter(D.loc[c, f], S.loc[c, f] * 100, s=6, color=ORANGE, alpha=0.6, lw=0, label='Crisis years')
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_title(LABEL[f], fontsize=9)
for ax in axs[:, 0]:
    ax.set_ylabel('SHAP value (%)')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, markerscale=2.5)
plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(FIG + 'shap_dependence.pdf')
plt.savefig(FIG + 'shap_dependence.png', dpi=150)
plt.close()

# ---------- Table 5: crisis vs normal (top tercile), bank-clustered bootstrap ----------
rng = np.random.default_rng(7)
REG = [('env', S2, D2), ('soc', S2, D2), ('gov', S2, D2), ('controv_rev', S2, D2),
       ('board_indep', S3, D3), ('board_female', S3, D3), ('ceo_duality', S3, D3), ('board_skills', S3, D3)]
reg = {}
for f, S, D in REG:
    if D[f].nunique() <= 2:
        top = D[f] == 1
    elif f == 'controv_rev':
        top = D[f] > 0
    else:
        top = D[f] >= D[f].quantile(2 / 3)
    sv = S[f] * 100
    banks = D.gvkey.unique()
    rows = {b: np.where(D.gvkey.values == b)[0] for b in banks}

    def stat(ix):
        t, c = top.values[ix], D['crisis'].values[ix] == 1
        return sv.values[ix][t & ~c].mean(), sv.values[ix][t & c].mean()
    n0, c0 = stat(np.arange(len(D)))
    diffs = []
    for _ in range(1000):
        ix = np.concatenate([rows[b] for b in rng.choice(banks, len(banks))])
        a, b_ = stat(ix)
        diffs.append(b_ - a)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    reg[f] = dict(normal=n0, crisis=c0, diff=c0 - n0, lo=lo, hi=hi,
                  n_crisis=int((top & (D.crisis == 1)).sum()))
N['regime'] = reg

# Figure 5: share of ESG + governance importance by year (M3)
esgcols = ['env', 'soc', 'controv_rev'] + BOARD
tot = S3.abs().sum(1)
share = S3[esgcols].abs().sum(1)
byy = pd.DataFrame({'y': D3.risk_year, 'esg': share, 'tot': tot}).groupby('y').agg(
    esg=('esg', 'sum'), tot=('tot', 'sum'), n=('tot', 'size'))
byy = byy[byy.n >= 10]
byy.index = byy.index.astype(int)
byy['share'] = byy.esg / byy.tot * 100
N['share_by_year'] = byy['share'].round(1).to_dict()
fig, ax = plt.subplots(figsize=(6.3, 2.8))
for y in CRISIS:
    if y in byy.index:
        ax.axvspan(y - 0.5, y + 0.5, color=ORANGE, alpha=0.15, lw=0)
ax.plot(byy.index, byy.share, color=BLUE, lw=2, marker='o', ms=4)
ax.set_ylabel('ESG and governance share\nof mean |SHAP| (%)')
ax.set_xlabel('Target year (crisis years shaded)')
ax.grid(axis='y', color='#e6e6e3', lw=0.6)
ax.set_ylim(0, max(byy.share) * 1.2)
ax.set_xticks([y for y in byy.index if y % 2 == 0])
plt.tight_layout()
plt.savefig(FIG + 'shap_time.pdf')
plt.savefig(FIG + 'shap_time.png', dpi=150)
plt.close()

# Figure 6: waterfall for the bank with the highest realised relative ES in 2023
r3 = R[('esg', 'M3', T)]
pr = r3['pred']['XGB']
c23 = D3.risk_year == 2023
i = D3.loc[c23, T].idxmax()
N['wf_rank_pred_2023'] = int(pr[c23].rank(ascending=False)[i])
N['wf_n_2023'] = int(c23.sum())
N['waterfall'] = dict(gvkey=str(D3.loc[i, 'gvkey']), fyear=int(D3.loc[i, 'fyear']),
                      pred=float(pr[i] * 100), actual=float(D3.loc[i, T] * 100),
                      base=float((pr - S3.sum(1)).iloc[i] * 100))
top = S3.loc[i].abs().sort_values(ascending=False).index[:12]
N['waterfall']['esg_sum'] = float(S3.loc[i, ['env', 'soc', 'controv_rev'] + BOARD].sum() * 100)
N['waterfall']['top'] = {LABEL[c]: round(S3.loc[i, c] * 100, 2) for c in top}
vals = S3.loc[i, top] * 100
fig, ax = plt.subplots(figsize=(6.3, 4.0))
yy = np.arange(len(top))[::-1]
ax.barh(yy, vals.values, color=[ORANGE if v > 0 else BLUE for v in vals.values], height=0.65)
for y_, v in zip(yy, vals.values):
    ax.text(v + (0.25 if v > 0 else -0.25), y_, f'{v:+.1f}', va='center',
            ha='left' if v > 0 else 'right', fontsize=8, color=INK)
ax.set_yticks(yy, [LABEL[c] for c in top])
ax.axvline(0, color=MUTED, lw=0.8)
rest = S3.loc[i].drop(top).sum() * 100
ax.set_xlabel('SHAP contribution to predicted relative expected shortfall (%)')
N['waterfall']['listed'] = float(vals.sum()); N['waterfall']['rest'] = float(rest)
ax.set_xlim(min(vals.min() - 2, -3), vals.max() + 3)
ax.grid(axis='x', color='#e6e6e3', lw=0.6); ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(FIG + 'shap_waterfall.pdf')
plt.savefig(FIG + 'shap_waterfall.png', dpi=150)
plt.close('all')

# ---------- Robustness: ranks and signs across targets ----------
rob = {}
for y in ['es5_loss_1y', 'semidev_ann_1y', 'var5_loss_1y', 'beta_down_1y', 'ncskew', 'duvol', 'es5_loss_3y']:
    row = {}
    for s in ('M1', 'M2', 'M3'):
        r = R[('esg', s, y + '_rel')]
        row['r2_' + s] = metrics(r['data'][y + '_rel'], r['pred']['XGB'], r['pred']['train_mean'])['R2oos']
    for s, feats in (('M2', ['env', 'soc', 'gov', 'controv_rev']), ('M3', ['board_indep', 'board_female'])):
        r = R[('esg', s, y + '_rel')]
        S = pd.DataFrame(r['shap'], columns=r['feats'])
        rk = S.abs().mean().rank(ascending=False).astype(int)
        for f in feats:
            row[f] = (int(rk[f]), S[f].corr(r['data'][f], method='spearman'), len(r['feats']))
    rob[y] = row
N['robust'] = rob

# stability across blocks (M3): Spearman rank correlation of importance between blocks
blk = {}
for lo, hi in BLOCKS_ESG:
    m = D3.risk_year.between(lo, hi)
    blk[f'{lo}-{hi}'] = S3[m].abs().mean()
B_ = pd.DataFrame(blk)
cc = B_.corr(method='spearman').values
N['block_rankcorr_mean'] = float(cc[np.triu_indices(len(cc), 1)].mean())
N['block_top5'] = {k: [LABEL[c] for c in v.sort_values(ascending=False).index[:5]] for k, v in blk.items()}

# ---------- Descriptive statistics (ESG sample) ----------
raw = read('bank_esg.csv')
desc_vars = ['esg', 'env', 'soc', 'gov', 'controv_rev', 'board_indep', 'board_female', 'ceo_duality',
             'board_size', 'log_mcap_t', 'eq_ta_w', 'roa_w', 'nim_w', 'npl_w', 'ltd_w', 'wholesale_w',
             'es5_loss_1y', 'semidev_ann_1y', 'ncskew', 'crash']
ds = raw[desc_vars].describe(percentiles=[.01, .5, .99]).T
N['desc'] = ds[['count', 'mean', 'std', '1%', '50%', '99%']].round(4).to_dict('index')

# ---------- Panel regressions ----------
N['panel'] = {}
for name in ('fe', 'nofe', 'alt'):
    N['panel'][name] = {k: dict(b={c: float(v) for c, v in r['params'].items() if c.endswith(('_z', '_zxc'))},
                                se={c: float(v) for c, v in r['se'].items() if c.endswith(('_z', '_zxc'))},
                                p={c: float(v) for c, v in r['p'].items() if c.endswith(('_z', '_zxc'))},
                                nobs=int(r['nobs']), r2w=float(r['r2w']), banks=int(r['entities']))
                        for k, r in P[name].items()}

N['n_esg'] = len(D3)
N['n_crisis'] = int(D3.crisis.sum())
N['crisis_counts'] = D3[D3.crisis == 1].risk_year.value_counts().sort_index().to_dict()
json.dump(N, open('numbers.json', 'w'), indent=1, default=float)
print(json.dumps({k: N[k] for k in ['perf', 'dm', 'level_M1', 'level_M2', 'exp_M1', 'exp_M2', 'exp_M3',
                                    'miss_M1', 'miss_M3', 'grp_M2', 'grp_M3', 'regime',
                                    'block_rankcorr_mean', 'crisis_counts']}, indent=1, default=float))


# ==================================================================== MODULE: outliers.py ====================================================================
"""Robustness of the results to outliers."""
import json
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
from linearmodels.panel import PanelOLS

from common import *
import ml
from ml import cross_fit, metrics, dm_test

T = 'es5_loss_1y_rel'
base = load('bank_esg.csv')
out = {}

# Diagnostics: how extreme is the target?
y = base[T]
out['target_desc'] = dict(skew=float(y.skew()), kurt=float(y.kurt()),
                          p1=float(y.quantile(.01)), p99=float(y.quantile(.99)),
                          min=float(y.min()), max=float(y.max()),
                          n_abs_gt_3sd=int((abs(y - y.mean()) > 3 * y.std()).sum()))


def wins(s, lo, hi):
    a, b = s.quantile([lo, hi])
    return s.clip(a, b)


def variants():
    v = {}
    d = base.copy()
    v['baseline'] = d
    d = base.copy(); d[T] = wins(d[T], .01, .99)
    for x in MARKET:
        d[x] = wins(d[x], .01, .99)
    v['wins_1_99'] = d
    d = base.copy(); d[T] = wins(d[T], .05, .95)
    for x in MARKET + FUND + PILLARS + BOARD:
        if d[x].nunique() > 2:
            d[x] = wins(d[x], .05, .95)
    v['wins_5_95'] = d
    lo, hi = base[T].quantile([.01, .99])
    v['trim_1_99'] = base[(base[T] > lo) & (base[T] < hi)].copy()
    v['no_gfc'] = base[~base.risk_year.isin([2008, 2009])].copy()
    return v


V = variants()

# ---------------- panel regressions
def panel(d, xvars, entity=True):
    df = d.copy()
    df['y'] = 100 * df[T]
    cols = []
    for v in xvars:
        df[v + '_z'] = (df[v] - df[v].mean()) / df[v].std()
        cols.append(v + '_z')
    df = df.set_index(['gvkey', 'risk_year'])
    r = PanelOLS(df['y'], df[cols + FUND + MARKET], entity_effects=entity, time_effects=True,
                 drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    return {c: (float(r.params[c]), float(r.pvalues[c])) for c in cols}, int(r.nobs)

out['panel'] = {}
for k, d in V.items():
    out['panel'][k] = dict(
        esg=panel(d, ['esg']),
        pillars=panel(d, ['env', 'soc', 'gov', 'controv_rev']),
        board=panel(d, ['env', 'soc', 'controv_rev'] + BOARD))
    print(k, out['panel'][k]['pillars'], flush=True)

# quantile (median) regression: robust to extreme targets
import statsmodels.formula.api as smf
d = base.copy()
d['y'] = 100 * d[T]
for v in ['env', 'soc', 'gov', 'controv_rev', 'board_female']:
    d[v + '_z'] = (d[v] - d[v].mean()) / d[v].std()
f = 'y ~ env_z + soc_z + gov_z + controv_rev_z + ' + ' + '.join(FUND + MARKET) + ' + C(risk_year)'
q = smf.quantreg(f, d).fit(q=0.5, max_iter=5000)
out['median_reg'] = {c: (float(q.params[c]), float(q.pvalues[c])) for c in ['env_z', 'soc_z', 'gov_z', 'controv_rev_z']}
print('median', out['median_reg'], flush=True)

# ---------------- machine learning: XGBoost, M1/M2/M3
out['ml'] = {}
for k in ['wins_1_99', 'trim_1_99', 'no_gfc']:
    d = V[k]
    res = {s: cross_fit(d, SPECS[s], T, BLOCKS_ESG, models=('XGB',), shap_on=(s != 'M1')) for s in SPECS}
    r = {s: metrics(res[s]['data'][T], res[s]['pred']['XGB'], res[s]['pred']['train_mean'])['R2oos'] for s in SPECS}
    for s in ('M2', 'M3'):
        r['p_' + s] = dm_test(res['M1']['data'][T], res['M1']['pred']['XGB'], res[s]['pred']['XGB'],
                              res['M1']['data'].risk_year)[2]
        S = pd.DataFrame(res[s]['shap'], columns=res[s]['feats']).abs().mean()
        esgc = [c for c in S.index if GROUP[c] in ('Environmental', 'Social', 'Governance pillar',
                                                    'Controversies', 'Board and pay')]
        r['esg_share_' + s] = float(S[esgc].sum() / S.sum() * 100)
    out['ml'][k] = r
    print(k, r, flush=True)

# Huber loss on the original target
ml.BASE['objective'] = 'reg:pseudohubererror'
ml.BASE['huber_slope'] = 0.2
res = {s: cross_fit(base, SPECS[s], T, BLOCKS_ESG, models=('XGB',), shap_on=False) for s in SPECS}
r = {s: metrics(res[s]['data'][T], res[s]['pred']['XGB'], res[s]['pred']['train_mean'])['R2oos'] for s in SPECS}
for s in ('M2', 'M3'):
    r['p_' + s] = dm_test(res['M1']['data'][T], res['M1']['pred']['XGB'], res[s]['pred']['XGB'],
                          res['M1']['data'].risk_year)[2]
out['ml']['huber'] = r
print('huber', r, flush=True)

json.dump(out, open('outliers.json', 'w'), indent=1)
print('saved')


# ==================================================================== MODULE: robust2.py ====================================================================
"""Additional robustness: ESG timing, reverse causality, multiple testing,
selection into Refinitiv coverage, size, and statistical power."""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from statsmodels.stats.multitest import multipletests

from common import *
from ml import cross_fit, metrics, dm_test

T = 'es5_loss_1y_rel'
CTRL = FUND + MARKET
esg = load('bank_esg.csv')
full = load('bank_m1.csv')
out = {}


def panel(d, xvars, y=T, entity=True, weights=None, extra=()):
    df = d.copy()
    df['y'] = 100 * df[y] if y == T else df[y]
    cols = []
    for v in xvars:
        df[v + '_z'] = (df[v] - df[v].mean()) / df[v].std()
        cols.append(v + '_z')
    df = df.set_index(['gvkey', 'risk_year'])
    w = df[weights] if weights else None
    r = PanelOLS(df['y'], df[cols + list(extra) + CTRL], entity_effects=entity, time_effects=True,
                 drop_absorbed=True, weights=w).fit(cov_type='clustered', cluster_entity=True)
    return dict(coef={c: [float(r.params[c]), float(r.std_errors[c]), float(r.pvalues[c])] for c in cols + list(extra)},
                nobs=int(r.nobs))


P4 = ['env', 'soc', 'gov', 'controv_rev']

# ------------------------------------------------------------------ 1. ESG measured in t-1
src = full[full.esg.notna()][['gvkey', 'fyear'] + ['esg'] + P4 + BOARD].copy()
src['fyear'] = src['fyear'] + 1
lag = esg.merge(src, on=['gvkey', 'fyear'], suffixes=('', '_lag'), how='inner')
for v in ['esg'] + P4 + BOARD:
    lag[v] = lag[v + '_lag']                        # replace with t-1 values
lag = lag.dropna(subset=['esg'] + P4)
out['lag'] = dict(n=len(lag), banks=int(lag.gvkey.nunique()),
                  esg=panel(lag, ['esg']), pillars=panel(lag, P4),
                  board=panel(lag.dropna(subset=BOARD), ['env', 'soc', 'controv_rev'] + BOARD))
res = {s: cross_fit(lag, SPECS[s], T, BLOCKS_ESG, models=('XGB',), shap_on=False) for s in ('M1', 'M2')}
out['lag']['r2'] = {s: float(metrics(res[s]['data'][T], res[s]['pred']['XGB'], res[s]['pred']['train_mean'])['R2oos'])
                    for s in res}
out['lag']['dm_p'] = float(dm_test(res['M1']['data'][T], res['M1']['pred']['XGB'], res['M2']['pred']['XGB'],
                                   res['M1']['data'].risk_year)[2])
print('lag', out['lag']['n'], out['lag']['pillars'], out['lag']['r2'], out['lag']['dm_p'], flush=True)

# ------------------------------------------------------------------ 2. Reverse causality: risk(t) -> ESG(t+1)
f = full[full.esg.notna()].copy()
nxt = f[['gvkey', 'fyear', 'esg'] + P4].copy()
nxt['fyear'] -= 1
rc = f.merge(nxt, on=['gvkey', 'fyear'], suffixes=('', '_next'))
rc['risk_t'] = rc['es5_loss_1y_t']                    # relative log ES in year t
rc['risk_t_z'] = (rc['risk_t'] - rc['risk_t'].mean()) / rc['risk_t'].std()
out['reverse'] = {}
for v in ['esg'] + P4:
    df = rc.set_index(['gvkey', 'fyear'])
    X = df[['risk_t_z', v] + [c for c in FUND] + ['log_mcap_t']]
    r = PanelOLS(df[v + '_next'], X, entity_effects=True, time_effects=True, drop_absorbed=True).fit(
        cov_type='clustered', cluster_entity=True)
    out['reverse'][v] = [float(r.params['risk_t_z']), float(r.std_errors['risk_t_z']),
                         float(r.pvalues['risk_t_z']), int(r.nobs)]
print('reverse', out['reverse'], flush=True)

# ------------------------------------------------------------------ 3. Multiple testing
base_board = panel(esg, ['env', 'soc', 'controv_rev'] + BOARD)
names = list(base_board['coef'])
pv = np.array([base_board['coef'][c][2] for c in names])
rej, padj, _, _ = multipletests(pv, alpha=0.05, method='fdr_bh')
out['fdr'] = {c: [float(p), float(q)] for c, p, q in zip(names, pv, padj)}
_, pbonf, _, _ = multipletests(pv, alpha=0.05, method='bonferroni')
out['bonf_women'] = float(pbonf[names.index('board_female_z')])
print('fdr', out['fdr']['board_female_z'], out['bonf_women'], flush=True)

# ------------------------------------------------------------------ 4. Selection into Refinitiv coverage
full['scored'] = full['esg'].notna().astype(int)
Xs = full[FUND + MARKET].copy()
Xs = pd.concat([Xs, pd.get_dummies(full['fyear'], prefix='y', drop_first=True, dtype=float)], axis=1)
Xs = sm.add_constant(Xs)
pr = sm.Probit(full['scored'], Xs).fit(disp=0, maxiter=200)
full['p_cov'] = pr.predict(Xs)
xb = Xs @ pr.params
from scipy.stats import norm
full['imr'] = norm.pdf(xb) / norm.cdf(xb).clip(1e-6)
esg2 = esg.merge(full[['gvkey', 'fyear', 'p_cov', 'imr']], on=['gvkey', 'fyear'], how='left')
esg2['ipw'] = 1 / esg2['p_cov'].clip(0.02, 1)
out['selection'] = dict(
    pseudo_r2=float(pr.prsquared),
    size_coef=[float(pr.params['log_mcap_t']), float(pr.pvalues['log_mcap_t'])],
    ipw_esg=panel(esg2, ['esg'], weights='ipw'),
    ipw_pillars=panel(esg2, P4, weights='ipw'),
    ipw_board=panel(esg2, ['env', 'soc', 'controv_rev'] + BOARD, weights='ipw'),
    heck_esg=panel(esg2, ['esg'], extra=('imr',)),
    heck_pillars=panel(esg2, P4, extra=('imr',)))
print('selection', out['selection']['ipw_pillars'], flush=True)

# ------------------------------------------------------------------ 5. Size
d = esg.copy()
for v in ['esg'] + P4:                               # size-adjusted ESG: residual on size within year
    Xz = pd.concat([d[['log_mcap_t']], pd.get_dummies(d['risk_year'], dtype=float)], axis=1)
    d[v + '_sa'] = d[v] - sm.OLS(d[v], Xz).fit().fittedvalues
out['size'] = dict(adj_esg=panel(d, ['esg_sa']), adj_pillars=panel(d, [v + '_sa' for v in P4]))
d['large'] = (d['log_mcap_t'] > d.groupby('risk_year')['log_mcap_t'].transform('median')).astype(int)
out['size']['large_esg'] = panel(d[d.large == 1], ['esg'])
out['size']['small_esg'] = panel(d[d.large == 0], ['esg'])
out['size']['large_pillars'] = panel(d[d.large == 1], P4)
out['size']['small_pillars'] = panel(d[d.large == 0], P4)
print('size', out['size']['adj_pillars'], out['size']['large_esg'], out['size']['small_esg'], flush=True)

# ------------------------------------------------------------------ 6. Power: minimum detectable effects
b = panel(esg, ['esg'])['coef']['esg_z']
pl = panel(esg, P4)['coef']
out['power'] = dict(
    esg=dict(coef=b[0], se=b[1], ci=[b[0] - 1.96 * b[1], b[0] + 1.96 * b[1]], mde80=2.8 * b[1]),
    **{v: dict(coef=pl[v + '_z'][0], se=pl[v + '_z'][1],
               ci=[pl[v + '_z'][0] - 1.96 * pl[v + '_z'][1], pl[v + '_z'][0] + 1.96 * pl[v + '_z'][1]],
               mde80=2.8 * pl[v + '_z'][1]) for v in P4},
    target_sd=float(esg[T].std() * 100),
    within_target_sd=float((esg[T] - esg.groupby('gvkey')[T].transform('mean')).std() * 100))
print('power', out['power'], flush=True)

json.dump(out, open('robust2.json', 'w'), indent=1)
print('saved')


# ==================================================================== MODULE: robust3.py ====================================================================
"""Equivalence tests, power simulation, alternative ESG measures and matching."""
import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from scipy.stats import norm

from common import *
from ml import cross_fit, metrics, dm_test

T = 'es5_loss_1y_rel'
CTRL = FUND + MARKET
esg = load('bank_esg.csv')
full = load('bank_m1.csv')
P4 = ['env', 'soc', 'gov', 'controv_rev']
out = {}
part = sys.argv[1] if len(sys.argv) > 1 else 'all'


def panel(d, xvars, y=T, entity=True, std=True):
    df = d.copy()
    df['y'] = 100 * df[y]
    cols = []
    for v in xvars:
        df[v + '_x'] = (df[v] - df[v].mean()) / df[v].std() if std else df[v]
        cols.append(v + '_x')
    df = df.set_index(['gvkey', 'risk_year'])
    r = PanelOLS(df['y'], df[cols + CTRL], entity_effects=entity, time_effects=True,
                 drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    return {c[:-2]: [float(r.params[c]), float(r.std_errors[c]), float(r.pvalues[c])] for c in cols}, int(r.nobs)


# ------------------------------------------------------------------ 3. Equivalence (TOST)
if part in ('all', 'tost'):
    res = {}
    b1, _ = panel(esg, ['esg'])
    b3, _ = panel(esg, P4)
    coefs = {'esg': b1['esg'], **{v: b3[v] for v in P4}}
    for v, (b, se, p) in coefs.items():
        row = dict(coef=b, se=se, ci90=[b - 1.645 * se, b + 1.645 * se])
        for delta in (3, 5):
            p_lo = 1 - norm.cdf((b + delta) / se)      # H0: b <= -delta
            p_hi = norm.cdf((b - delta) / se)          # H0: b >= +delta
            row[f'tost_{delta}'] = float(max(p_lo, p_hi))
            row[f'p_protect_{delta}'] = float(p_lo)    # one-sided: effect is not a reduction > delta
        res[v] = row
    out['tost'] = res
    print('tost', {k: (round(v['tost_5'], 3), round(v['p_protect_5'], 4)) for k, v in res.items()}, flush=True)

# ------------------------------------------------------------------ 5. Alternative ESG measures
if part in ('all', 'alt'):
    alt = {}
    for v in ['esgc', 'mgmt', 'shrhold', 'csrstrat']:
        alt[v] = dict(fe=panel(esg, [v])[0][v], nofe=panel(esg, [v], entity=False)[0][v])
    # changes in ESG
    src = full[full.esg.notna()][['gvkey', 'fyear', 'esg'] + P4].copy()
    src['fyear'] += 1
    ch = esg.merge(src, on=['gvkey', 'fyear'], suffixes=('', '_prev'))
    for v in ['esg'] + P4:
        ch['d_' + v] = ch[v] - ch[v + '_prev']
    r1, n1 = panel(ch, ['d_esg'])
    r2, _ = panel(ch, ['d_' + v for v in P4])
    alt['changes'] = dict(d_esg=r1['d_esg'], **{k: r2[k] for k in r2}, n=n1)
    # extreme quintiles within year
    q = esg.copy()
    q['qr'] = q.groupby('risk_year')['esg'].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False))
    q['top'] = (q.qr == 4).astype(float)
    q['bottom'] = (q.qr == 0).astype(float)
    r3, n3 = panel(q, ['top', 'bottom'], std=False)
    alt['quintiles'] = dict(top=r3['top'], bottom=r3['bottom'], n=n3)
    r4, _ = panel(q, ['top', 'bottom'], std=False, entity=False)
    alt['quintiles_nofe'] = dict(top=r4['top'], bottom=r4['bottom'])
    out['alt'] = alt
    print('alt', json.dumps(alt)[:1500], flush=True)

# ------------------------------------------------------------------ 7. Propensity score matching
if part in ('all', 'psm'):
    d = esg.copy()
    d['ter'] = d.groupby('risk_year')['esg'].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False))
    m = d[d.ter.isin([0, 2])].copy()
    m['treat'] = (m.ter == 2).astype(int)
    cov = ['log_mcap_t', 'eq_ta_w', 'roa_w', 'npl_w', 'wholesale_w', 'ltd_w', 'nonint_share_w',
           'beta_1y_t', 'es5_loss_1y_t', 'idio_vol_ann_1y_t']
    X = sm.add_constant(pd.concat([m[cov], pd.get_dummies(m.risk_year, prefix='y', drop_first=True, dtype=float)], axis=1))
    lg = sm.Logit(m.treat, X).fit(disp=0, maxiter=500, method='bfgs')
    m['ps'] = lg.predict(X)
    m['lps'] = np.log(m.ps / (1 - m.ps))
    cal = 0.2 * m.lps.std()

    def match(df):
        pairs = []
        for yr, g in df.groupby('risk_year'):
            t, c = g[g.treat == 1], g[g.treat == 0]
            if len(c) == 0:
                continue
            for i, r in t.iterrows():
                dist = (c.lps - r.lps).abs()
                j = dist.idxmin()
                if dist[j] <= cal:
                    pairs.append((i, j))
        return pairs

    pairs = match(m)
    ti = [p[0] for p in pairs]
    ci = [p[1] for p in pairs]

    def smd(v, a, b):
        return float((a[v].mean() - b[v].mean()) / np.sqrt((a[v].var() + b[v].var()) / 2))

    bal = {v: dict(before=smd(v, m[m.treat == 1], m[m.treat == 0]),
                   after=smd(v, m.loc[ti], m.loc[ci])) for v in cov}
    res = dict(n_treated=int(m.treat.sum()), n_matched=len(pairs), n_controls_used=len(set(ci)), balance=bal)
    rng = np.random.default_rng(11)
    tg = {'es5_loss_1y_rel': 'ES', 'semidev_ann_1y_rel': 'Semi-deviation', 'var5_loss_1y_rel': 'VaR',
          'ncskew_rel': 'NCSKEW'}
    for y, lab in tg.items():
        diff = (m.loc[ti, y].values - m.loc[ci, y].values) * (100 if y != 'ncskew_rel' else 1)
        gk = m.loc[ti, 'gvkey'].values
        cr = m.loc[ti, 'crisis'].values
        banks = np.unique(gk)
        idx = {b: np.where(gk == b)[0] for b in banks}

        def boot(mask):
            vals = []
            for _ in range(1000):
                ix = np.concatenate([idx[b] for b in rng.choice(banks, len(banks))])
                ix = ix[mask[ix]]
                vals.append(diff[ix].mean())
            return np.array(vals)
        allm = np.ones(len(diff), bool)
        for nm, msk in (('all', allm), ('crisis', cr == 1), ('normal', cr == 0)):
            bs = boot(msk)
            est = diff[msk].mean()
            se = bs.std()
            res[f'{lab}_{nm}'] = dict(att=float(est), se=float(se), p=float(2 * (1 - norm.cdf(abs(est / se)))),
                                      n=int(msk.sum()))
    out['psm'] = res
    print('psm', {k: v for k, v in res.items() if k != 'balance'}, flush=True)
    print('balance', {k: (round(v['before'], 2), round(v['after'], 2)) for k, v in bal.items()}, flush=True)

# ------------------------------------------------------------------ 4. Power simulation (injected effects)
if part in ('all', 'sim'):
    sim = {}
    zg = (esg['gov'] - esg['gov'].mean()) / esg['gov'].std()
    for delta in (0, 3, 5, 10):
        d = esg.copy()
        d[T] = d[T] - (delta / 100) * zg
        d[T] = d[T] - d.groupby('risk_year')[T].transform('mean')
        pr, _ = panel(d, ['env', 'soc', 'gov', 'controv_rev'])
        r1 = cross_fit(d, M1, T, BLOCKS_ESG, models=('XGB',), shap_on=False)
        r2 = cross_fit(d, M2, T, BLOCKS_ESG, models=('XGB',), shap_on=True)
        S = pd.DataFrame(r2['shap'], columns=r2['feats'])
        imp = S.abs().mean().sort_values(ascending=False)
        R1 = metrics(r1['data'][T], r1['pred']['XGB'], r1['pred']['train_mean'])['R2oos']
        R2 = metrics(r2['data'][T], r2['pred']['XGB'], r2['pred']['train_mean'])['R2oos']
        dm = dm_test(r1['data'][T], r1['pred']['XGB'], r2['pred']['XGB'], r1['data'].risk_year)
        sim[delta] = dict(fe_gov=pr['gov'], r2_m1=float(R1), r2_m2=float(R2), dm_diff=float(dm[0]), dm_p=float(dm[2]),
                          gov_rank=int(list(imp.index).index('gov') + 1), gov_share=float(imp['gov'] / imp.sum() * 100),
                          gov_sign=float(S['gov'].corr(r2['data']['gov'], method='spearman')))
        print('sim', delta, sim[delta], flush=True)
    out['sim'] = sim

json.dump(out, open(f'robust3_{part}.json', 'w'), indent=1)
print('saved', part)


# ==================================================================== MODULE: event.py ====================================================================
"""Crisis-window returns of banks and ESG (event study).

Input : crisis_returns.csv (from 05_crisis_returns.sas)
Output: event.json

For each crisis window (GFC, COVID, SVB) we regress the bank's buy-and-hold
return (raw and market-adjusted, in percent) and its maximum drawdown during
the window on ESG measured in the last fiscal year before the window, with
bank characteristics as controls and heteroskedasticity-robust standard
errors (HC1). ESG variables are standardised within each window.
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import DATA_DIR

CTRL = ['log_mcap_t', 'eq_ta_w', 'roa_w', 'npl_w', 'wholesale_w', 'ltd_w', 'nonint_share_w',
        'beta_1y_t', 'es5_loss_1y_t']
SPEC = {'esg': ['esg'], 'pillars': ['env', 'soc', 'gov', 'controv_rev'],
        'board': ['board_female', 'board_indep', 'ceo_duality']}
OUTCOMES = {'bhr': 100, 'bhar': 100, 'mdd_loss': 100}


def fit(d, y, xs):
    df = d.dropna(subset=[y] + xs + CTRL).copy()
    for v in xs:
        df[v] = (df[v] - df[v].mean()) / df[v].std()
    X = sm.add_constant(df[xs + CTRL])
    r = sm.OLS(df[y] * OUTCOMES[y], X).fit(cov_type='HC1')
    return dict(coef={v: [float(r.params[v]), float(r.bse[v]), float(r.pvalues[v])] for v in xs},
                n=int(r.nobs), r2=float(r.rsquared))


def main():
    path = os.path.join(DATA_DIR, 'crisis_returns.csv')
    if not os.path.exists(path):
        print('crisis_returns.csv not found - run 05_crisis_returns.sas first')
        return
    d = pd.read_csv(path)
    out = {'counts': {}}
    for ev, g in d.groupby('event'):
        out['counts'][ev] = dict(banks=int(len(g)), with_esg=int(g['esg'].notna().sum()),
                                 exited=int(g['exited'].sum()),
                                 mean_bhr=float(g['bhr'].mean() * 100),
                                 mean_bhr_esg=float(g.loc[g['esg'].notna(), 'bhr'].mean() * 100))
        for y in OUTCOMES:
            for name, xs in SPEC.items():
                try:
                    out[f'{ev}|{y}|{name}'] = fit(g, y, xs)
                except Exception as e:          # too few banks with ESG (e.g., GFC)
                    out[f'{ev}|{y}|{name}'] = dict(error=str(e))
    # pooled COVID and SVB windows with an event indicator
    pool = d[d['event'].isin(['COVID', 'SVB'])].copy()
    if len(pool):
        pool = pd.concat([pool, pd.get_dummies(pool['event'], drop_first=True, dtype=float)], axis=1)
        evd = [c for c in pool.columns if c in ('SVB',)]
        for name, xs in SPEC.items():
            df = pool.dropna(subset=['bhr'] + xs + CTRL).copy()
            for v in xs:
                df[v] = df.groupby('event')[v].transform(lambda s: (s - s.mean()) / s.std())
            X = sm.add_constant(df[xs + CTRL + evd])
            r = sm.OLS(df['bhr'] * 100, X).fit(cov_type='cluster', cov_kwds={'groups': df['gvkey']})
            out[f'pooled|bhr|{name}'] = dict(coef={v: [float(r.params[v]), float(r.bse[v]), float(r.pvalues[v])]
                                                   for v in xs}, n=int(r.nobs))
    json.dump(out, open('event.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, v)


if __name__ == '__main__':
    main()


# ==================================================================== MODULE: robust_new.py ====================================================================
"""Robustness to (i) adding the last trading year of banks that stop trading
(failed or acquired banks; short_window_1y = 1) and (ii) the source of the ESG
scores (numeric scores versus letter-grade midpoints).

Input : bank_esg.csv, bank_analysis.csv (from 04_merge_samples.sas)
Output: robust_new.json

Banks in their last trading year often lack Refinitiv board data for that
fiscal year, so they are added to the ESG sample when the fundamentals, market
controls, ESG pillars and the 1-year targets are available (models M1 and M2).
"""
import json

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

from common import *
from ml import cross_fit, metrics, dm_test

T = 'es5_loss_1y_rel'
P4 = ['env', 'soc', 'gov', 'controv_rev']


def panel(d, xvars):
    df = d.copy()
    df['y'] = 100 * df[T]
    cols = []
    for v in xvars:
        df[v + '_z'] = (df[v] - df[v].mean()) / df[v].std()
        cols.append(v + '_z')
    df = df.dropna(subset=['y'] + cols + FUND + MARKET).set_index(['gvkey', 'risk_year'])
    r = PanelOLS(df['y'], df[cols + FUND + MARKET], entity_effects=True, time_effects=True,
                 drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    return {c: [float(r.params[c]), float(r.std_errors[c]), float(r.pvalues[c])] for c in cols}, int(r.nobs)


def main():
    out = {}
    base = read('bank_esg.csv')                         # main ESG sample (no short windows)
    if 'short_window_1y' not in base:
        print('bank_esg.csv has no short_window_1y column - rerun the SAS programs first')
        return
    allrows = read('bank_analysis.csv', include_short=True)
    need = M1 + P4 + ['esg', 'es5_loss_1y', 'semidev_ann_1y']
    add = allrows[(allrows.short_window_1y == 1) & allrows[need].notna().all(axis=1)
                  & allrows.fyear.ge(2002)]
    add = add[[c for c in base.columns if c in add.columns]]
    out['added'] = dict(n=int(len(add)), banks=int(add.gvkey.nunique()),
                        distress=int(add['distress_exit'].sum()),
                        by_risk_year=add.risk_year.value_counts().sort_index().to_dict(),
                        rows=add[['gvkey', 'fyear', 'risk_year', 'es5_loss_1y', 'distress_exit', 'esg']]
                        .round(4).to_dict('records'))
    d = prepare(pd.concat([base, add], ignore_index=True))
    d0 = prepare(base)
    res = {}
    for lab, dd in (('baseline', d0), ('with_exits', d)):
        r = dict(n=int(len(dd)), esg=panel(dd, ['esg']), pillars=panel(dd, P4))
        cf = {s: cross_fit(dd, SPECS[s], T, BLOCKS_ESG, models=('XGB',), shap_on=False,
                           required=M1 + P4) for s in ('M1', 'M2')}
        r['r2'] = {s: float(metrics(cf[s]['data'][T], cf[s]['pred']['XGB'], cf[s]['pred']['train_mean'])['R2oos'])
                   for s in cf}
        r['dm_p'] = float(dm_test(cf['M1']['data'][T], cf['M1']['pred']['XGB'], cf['M2']['pred']['XGB'],
                                  cf['M1']['data'].risk_year)[2])
        # predictions for the added banks: did the model rank them as risky?
        if lab == 'with_exits':
            p = cf['M2']['data'][['gvkey', 'fyear', 'risk_year', T]].copy()
            p['pred'] = cf['M2']['pred']['XGB'].values
            p['pct_rank'] = p.groupby('risk_year')['pred'].rank(pct=True)
            p['actual_pct_rank'] = p.groupby('risk_year')[T].rank(pct=True)
            k = p.merge(add[['gvkey', 'fyear']], on=['gvkey', 'fyear'])
            r['exit_banks'] = k.round(3).to_dict('records')
        res[lab] = r
        print(lab, {k: v for k, v in r.items() if k != 'exit_banks'}, flush=True)
    out.update(res)
    out['grade_share_main_sample'] = float(base['score_from_grade'].mean()) if 'score_from_grade' in base else None
    json.dump(out, open('robust_new.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()


# ==================================================================== MODULE: mechanism.py ====================================================================
"""Mechanism tests: which theory of ESG and risk fits banks?

Input : bank_esg.csv, crisis_returns.csv
Output: mechanism.json

Insurance view   : ESG protects, and more so where stakeholders are not
                   covered by the safety net (banks that rely on wholesale,
                   non-deposit funding; smaller banks without implicit
                   guarantees) and in crises.
Safety-net view  : ESG is redundant in banks; no effect in any group.
Agency view      : ESG goes with higher risk where governance is weak.
Measurement view : scores reflect size and reporting rather than conduct.

(A) Panel regressions, bank and year fixed effects, bank-clustered errors:
    100 x ln ES(t+1) on ESG (per SD), a moderator (per SD) and ESG x moderator.
(B) Crisis windows (COVID 2020, SVB 2023): buy-and-hold return on
    ESG x wholesale funding, robust errors.
(C) What ESG scores measure: ESG on size and bank characteristics, year FE.
(D) Optional stakeholder items (category scores, reporting, community
    lending, donations), used when 04_merge_samples.sas has exported them.
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

from common import *

d = load('bank_esg.csv')
d['y'] = 100 * np.log(d['es5_loss_1y'])
CTRL = FUND + MARKET
ESGV = ['esg', 'env', 'soc', 'gov', 'controv_rev']
d['non_dep'] = 1 - d['dep_share_w']               # non-deposit funding share
MODS = {'wholesale_w': 'Wholesale funding', 'ltd_w': 'Loans / deposits',
        'log_mcap_t': 'Size (log market cap)', 'eq_ta_w': 'Equity / assets',
        'ceo_duality': 'CEO duality', 'staggered': 'Staggered board'}


def z(s):
    return (s - s.mean()) / s.std()


def fe(df, y, xs, entity=True):
    df = df.dropna(subset=[y] + xs).set_index(['gvkey', 'risk_year'])
    r = PanelOLS(df[y], df[xs], entity_effects=entity, time_effects=True,
                 drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)
    return r


def pack(r, keys):
    return {k: [float(r.params[k]), float(r.std_errors[k]), float(r.pvalues[k])] for k in keys
            if k in r.params.index} | {'n': int(r.nobs), 'banks': int(r.entity_info['total'])}


out = {}

# ---- (A) ESG x moderator ---------------------------------------------------
for v in ESGV:
    d[v + '_z'] = z(d[v])
for m, lab in MODS.items():
    d['m_z'] = z(d[m])
    for v in ['esg', 'soc', 'gov']:
        d['x'] = d[v + '_z'] * d['m_z']
        ctrl = [c for c in CTRL if c != m]
        r = fe(d, 'y', [v + '_z', 'm_z', 'x'] + ctrl)
        out[f'A|{v}|{m}'] = pack(r, [v + '_z', 'm_z', 'x']) | {'label': lab}

# split at the median of wholesale funding and of size (within year)
for m in ['wholesale_w', 'log_mcap_t']:
    hi = d[m] > d.groupby('risk_year')[m].transform('median')
    for name, g in (('high', d[hi]), ('low', d[~hi])):
        r = fe(g, 'y', ['esg_z'] + CTRL)
        out[f'A_split|{m}|{name}'] = pack(r, ['esg_z'])

# ESG x crisis type (target years 2020 and 2023; too few ESG banks in 2008-09)
d['c2020'] = (d['risk_year'] == 2020).astype(float)
d['c2023'] = (d['risk_year'] == 2023).astype(float)
for v in ['esg', 'soc', 'gov']:
    d['x20'] = d[v + '_z'] * d['c2020']
    d['x23'] = d[v + '_z'] * d['c2023']
    r = fe(d, 'y', [v + '_z', 'x20', 'x23'] + CTRL)
    out[f'A_crisis|{v}'] = pack(r, [v + '_z', 'x20', 'x23'])
# triple: does ESG help banks with runnable funding in a crisis year?
d['wz'] = z(d['wholesale_w'])
d['cr'] = d['c2020'] + d['c2023']
d['e_w'] = d['esg_z'] * d['wz']
d['e_c'] = d['esg_z'] * d['cr']
d['w_c'] = d['wz'] * d['cr']
d['e_w_c'] = d['esg_z'] * d['wz'] * d['cr']
r = fe(d, 'y', ['esg_z', 'wz', 'e_w', 'e_c', 'w_c', 'e_w_c'] + [c for c in CTRL if c != 'wholesale_w'])
out['A_triple'] = pack(r, ['esg_z', 'e_w', 'e_c', 'w_c', 'e_w_c'])

# ---- (B) crisis-window returns ------------------------------------------------
path = os.path.join(DATA_DIR, 'crisis_returns.csv')
if os.path.exists(path):
    c = pd.read_csv(path)
    EC = ['log_mcap_t', 'eq_ta_w', 'roa_w', 'npl_w', 'ltd_w', 'nonint_share_w',
          'beta_1y_t', 'es5_loss_1y_t']
    for ev in ['COVID', 'SVB']:
        g = c[c['event'] == ev].dropna(subset=['bhr', 'esg', 'wholesale_w'] + EC).copy()
        for v in ['esg', 'soc', 'gov']:
            g['e'] = z(g[v]); g['w'] = z(g['wholesale_w']); g['ew'] = g['e'] * g['w']
            for yv in ['bhr', 'mdd_loss']:
                r = sm.OLS(100 * g[yv], sm.add_constant(g[['e', 'w', 'ew'] + EC])).fit(cov_type='HC1')
                out[f'B|{ev}|{yv}|{v}'] = {k: [float(r.params[k]), float(r.bse[k]), float(r.pvalues[k])]
                                           for k in ['e', 'w', 'ew']} | {'n': int(r.nobs)}

# ---- (C) what do ESG scores measure? -------------------------------------------
X = ['log_mcap_t', 'eq_ta_w', 'roa_w', 'npl_w', 'wholesale_w', 'nonint_share_w', 'mtb_w']
for v in ['esg', 'env', 'soc', 'gov']:
    g = d.dropna(subset=[v] + X).copy()
    for k in X:
        g[k] = z(g[k])
    r = fe(g, v, X, entity=False)
    r0 = fe(g, v, ['log_mcap_t'], entity=False)
    out[f'C|{v}'] = pack(r, X) | {'r2_within_year': float(r.rsquared_within),
                                  'r2_size_only': float(r0.rsquared_within),
                                  'sd': float(d[v].std())}

# scores and reporting: how much of the score do size and CSR reporting explain?
REP = [v for v in ('csr_report', 'csr_committee') if v in d and d[v].notna().sum() > 300]
if REP:
    for v in ['esg', 'env', 'soc', 'gov']:
        g = d.dropna(subset=[v, 'log_mcap_t'] + REP).copy()
        g['log_mcap_t'] = z(g['log_mcap_t'])
        r = fe(g, v, ['log_mcap_t'] + REP, entity=False)
        rb = fe(g, v, ['log_mcap_t'] + REP, entity=True)
        out[f'C_rep|{v}'] = pack(r, ['log_mcap_t'] + REP) | {
            'r2_within_year': float(r.rsquared_within),
            'bankfe': {k: [float(rb.params[k]), float(rb.std_errors[k]), float(rb.pvalues[k])] for k in REP}}

# ---- (D) optional stakeholder items --------------------------------------------
OPT = {'cat_community': 'Community score', 'cat_product': 'Product responsibility score',
       'cat_workforce': 'Workforce score', 'cat_humanrights': 'Human rights score',
       'cat_emissions': 'Emissions score', 'cat_resource': 'Resource use score',
       'cat_innovation': 'Environmental innovation score',
       'shrhold': 'Shareholders score', 'mgmt': 'Management score',
       'csrstrat': 'CSR strategy score',
       'csr_report': 'CSR report', 'csr_audit': 'CSR report external audit',
       'gri': 'GRI guidelines', 'csr_committee': 'CSR committee',
       'comm_lending': 'Community lending and investments',
       'donations_rev': 'Donations / revenues', 'ethics_controv': 'Business ethics controversies',
       'consumer_controv': 'Consumer complaints controversies',
       'equator': 'Equator Principles or environmental project financing',
       'golden_parachute': 'Golden parachute', 'poison_pill': 'Poison pill',
       'antitakeover': 'More than two anti-takeover devices',
       'crisis_mgmt': 'Crisis management systems', 'whistleblower': 'Whistleblower protection',
       'co2_rev': 'CO2 emissions / revenues', 'co2_est': 'Estimated CO2 emissions'}
for v, lab in OPT.items():
    if v in d and d[v].notna().sum() >= 300 and d[v].nunique() > 1:
        g = d.dropna(subset=[v]).copy()
        g['v_z'] = z(g[v])
        try:
            r = fe(g, 'y', ['v_z'] + CTRL)
            r2 = fe(g, 'y', ['v_z'] + CTRL, entity=False)
            out[f'D|{v}'] = pack(r, ['v_z']) | {'label': lab, 'yearfe': pack(r2, ['v_z'])['v_z'],
                                               'mean': float(d[v].mean())}
        except Exception as e:
            out[f'D|{v}'] = {'error': str(e), 'label': lab}
    else:
        out[f'D|{v}'] = {'missing': True, 'label': lab,
                         'n': int(d[v].notna().sum()) if v in d else 0}

json.dump(out, open('mechanism.json', 'w'), indent=1)
for k, v in out.items():
    if not v.get('missing'):
        print(k, {a: ([round(x, 3) for x in b] if isinstance(b, list) else b) for a, b in v.items()})
print('optional items not in the data:', [k[2:] for k, v in out.items() if v.get('missing')])


# ==================================================================== MODULE: sample_tests.py ====================================================================
"""Sample-composition tests: start year, minimum history, balanced panels.

Input : bank_esg.csv
Output: sample_tests.json

For each sample we re-estimate (a) the panel regressions of 100 x ln ES(t+1)
on the ESG score, ESG x crisis and ESG x wholesale funding (bank and year
fixed effects, bank-clustered errors) and (b) the cross-fitted XGBoost
models M1 (fundamentals and market risk) and M2 (plus ESG pillars).

Samples
  start year   : fiscal years from 2002 (paper), 2006, 2010, 2015
  min. history : banks with at least 3, 4 or 5 bank-years
  balanced     : banks observed in every fiscal year of 2016-2023,
                 2017-2023 or 2018-2023
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

from common import *
import ml

warnings.filterwarnings('ignore')
RUN_ML = '--no-ml' not in sys.argv

d0 = load('bank_esg.csv')
d0['y'] = 100 * np.log(d0['es5_loss_1y'])
d0['nb'] = d0.groupby('gvkey')['gvkey'].transform('size')
CTRL = FUND + MARKET


def balanced(a, b):
    g = d0[d0['fyear'].between(a, b)]
    n = g.groupby('gvkey').size()
    return g[g['gvkey'].isin(n[n == b - a + 1].index)]


SAMPLES = {
    'All (paper)': d0,
    'Start 2006': d0[d0['fyear'] >= 2006],
    'Start 2010': d0[d0['fyear'] >= 2010],
    'Start 2015': d0[d0['fyear'] >= 2015],
    'Min 3 years': d0[d0['nb'] >= 3],
    'Min 4 years': d0[d0['nb'] >= 4],
    'Min 5 years': d0[d0['nb'] >= 5],
    'Balanced 2016-2023': balanced(2016, 2023),
    'Balanced 2017-2023': balanced(2017, 2023),
    'Balanced 2018-2023': balanced(2018, 2023),
}


def fe(d, xs):
    df = d.set_index(['gvkey', 'risk_year'])
    return PanelOLS(df['y'], df[xs + CTRL], entity_effects=True, time_effects=True,
                    drop_absorbed=True).fit(cov_type='clustered', cluster_entity=True)


def cell(r, k):
    return [float(r.params[k]), float(r.std_errors[k]), float(r.pvalues[k])]


out = {}
for name, d in SAMPLES.items():
    d = d.copy().reset_index(drop=True)
    for v in ['esg', 'env', 'soc', 'gov', 'controv_rev', 'wholesale_w']:
        d[v + '_z'] = (d[v] - d[v].mean()) / d[v].std()
    d['xc'] = d['esg_z'] * d['crisis']
    d['xw'] = d['esg_z'] * d['wholesale_w_z']
    r1 = fe(d, ['esg_z'])
    r2 = fe(d, ['esg_z', 'xc'])
    r3 = fe(d, ['esg_z', 'xw'])
    r4 = fe(d, ['env_z', 'soc_z', 'gov_z', 'controv_rev_z'])
    r5 = fe(d, ['env_z', 'soc_z', 'controv_rev_z'] + BOARD)
    ci = r1.conf_int().loc['esg_z']
    row = dict(n=int(len(d)), banks=int(d['gvkey'].nunique()),
               esg=cell(r1, 'esg_z'), ci=[float(ci.iloc[0]), float(ci.iloc[1])],
               esg_x_crisis=cell(r2, 'xc'), esg_x_wholesale=cell(r3, 'xw'),
               env=cell(r4, 'env_z'), soc=cell(r4, 'soc_z'), gov=cell(r4, 'gov_z'),
               board_female=cell(r5, 'board_female'))
    if RUN_ML:
        blocks = [b for b in BLOCKS_ESG if d['risk_year'].between(*b).any()]
        for s in ('M1', 'M2'):
            r = ml.cross_fit(d, SPECS[s], 'es5_loss_1y_rel', blocks, models=('XGB',),
                             shap_on=(s == 'M2'))
            m = ml.metrics(r['data']['es5_loss_1y_rel'], r['pred']['XGB'], r['pred']['train_mean'])
            row['r2_' + s] = float(m['R2oos'])
            if s == 'M2':
                S = pd.DataFrame(r['shap'], columns=r['feats']).abs().mean()
                row['esg_share'] = float((S / S.sum())[PILLARS].sum())
    out[name] = row
    print(name, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v)
                 for k, v in row.items()}, flush=True)
    json.dump(out, open('sample_tests.json', 'w'), indent=1)


# ==================================================================== MODULE: tables.py ====================================================================
"""Collect all results into one Excel workbook (results_tables.xlsx).

Each sheet corresponds to a table in the paper. Run after the other scripts.
"""
import json
import os

import pandas as pd

from common import LABEL


def j(name):
    return json.load(open(name)) if os.path.exists(name) else None


def coef_rows(d, prefix=''):
    rows = []
    for var, (b, se, p) in d.items():
        rows.append(dict(variable=prefix + var, coef=b, se=se, p=p))
    return rows


N = j('numbers.json')
sheets = {}
if N:
    sheets['T2_descriptives'] = pd.DataFrame(N['desc']).T
    sheets['T3_performance'] = pd.DataFrame(N['perf']).T
    sheets['T3_dm_tests'] = pd.DataFrame(N['dm']).T
    imp = pd.DataFrame({'M2_mean_abs_SHAP_pct': pd.Series(N['imp_M2']), 'M3_mean_abs_SHAP_pct': pd.Series(N['imp_M3']),
                        'M2_sign': pd.Series(N['sign_M2']), 'M3_sign': pd.Series(N['sign_M3'])})
    if 'boot_M2' in N:
        imp['M2_CI_low'] = pd.Series({k: v[0] for k, v in N['boot_M2'].items()})
        imp['M2_CI_high'] = pd.Series({k: v[1] for k, v in N['boot_M2'].items()})
    imp.index = [LABEL.get(i, i) for i in imp.index]
    sheets['F2_F3_shap_importance'] = imp.sort_values('M3_mean_abs_SHAP_pct', ascending=False)
    sheets['F3_shap_groups'] = pd.DataFrame({'M2_pct': N['grp_M2'], 'M3_pct': N['grp_M3']})
    sheets['T4_crisis_vs_normal'] = pd.DataFrame(N['regime']).T
    sheets['F5_share_by_year'] = pd.Series(N['share_by_year'], name='esg_gov_share_pct').to_frame()
    rows = []
    for name in ('fe', 'nofe', 'alt'):
        for col, r in N['panel'][name].items():
            for v in r['b']:
                rows.append(dict(model=name, column=col, variable=v, coef=r['b'][v], se=r['se'][v], p=r['p'][v],
                                 nobs=r['nobs'], r2_within=r['r2w']))
    sheets['T5_panel_regressions'] = pd.DataFrame(rows)
    sheets['T10_alt_targets'] = pd.DataFrame(N['robust']).T.astype(str)

O = j('outliers.json')
if O:
    rows = []
    for k, v in O['panel'].items():
        for spec, (c, n) in v.items():
            for var, (b, p) in c.items():
                rows.append(dict(variant=k, spec=spec, variable=var, coef=b, p=p, nobs=n))
    sheets['T6_outliers_panel'] = pd.DataFrame(rows)
    sheets['T6_outliers_ml'] = pd.DataFrame(O['ml']).T

R2 = j('robust2.json')
if R2:
    rows = []
    for blk in ('lag', 'selection', 'size'):
        for k, v in R2[blk].items():
            if isinstance(v, dict) and 'coef' in v:
                rows += [dict(block=blk, spec=k, **r) for r in coef_rows(v['coef'])]
    sheets['T7_further_robustness'] = pd.DataFrame(rows)
    sheets['T7_reverse_causality'] = pd.DataFrame(R2['reverse'], index=['coef', 'se', 'p', 'nobs']).T
    sheets['T7_fdr'] = pd.DataFrame(R2['fdr'], index=['p', 'q_bh']).T
    sheets['T7_power'] = pd.DataFrame({k: v for k, v in R2['power'].items() if isinstance(v, dict)}).T.astype(str)

R3 = {k: j(f'robust3_{k}.json') for k in ('tost', 'alt', 'psm', 'sim')}
if R3['tost']:
    sheets['T8_equivalence'] = pd.DataFrame(R3['tost']['tost']).T.astype(str)
if R3['alt']:
    sheets['T8_alt_measures'] = pd.json_normalize(R3['alt']['alt']).T
if R3['psm']:
    sheets['T9_matching'] = pd.DataFrame({k: v for k, v in R3['psm']['psm'].items() if isinstance(v, dict)
                                          and 'att' in v}).T
    sheets['T9_matching_balance'] = pd.DataFrame(R3['psm']['psm']['balance']).T
if R3['sim']:
    sheets['T9_power_simulation'] = pd.DataFrame(R3['sim']['sim']).T.astype(str)

E = j('event.json')
if E:
    rows = []
    for k, v in E.items():
        if k == 'counts' or 'coef' not in v:
            continue
        ev, y, spec = k.split('|')
        rows += [dict(event=ev, outcome=y, spec=spec, n=v['n'], **r) for r in coef_rows(v['coef'])]
    sheets['crisis_event_study'] = pd.DataFrame(rows)
    sheets['crisis_counts'] = pd.DataFrame(E['counts']).T

RN = j('robust_new.json')
if RN:
    rows = []
    for lab in ('baseline', 'with_exits'):
        if lab in RN:
            for spec in ('esg', 'pillars'):
                rows += [dict(sample=lab, spec=spec, nobs=RN[lab][spec][1], **r)
                         for r in coef_rows(RN[lab][spec][0])]
            rows.append(dict(sample=lab, spec='xgb', variable='R2oos M1 / M2, DM p',
                             coef=RN[lab]['r2']['M1'], se=RN[lab]['r2']['M2'], p=RN[lab]['dm_p']))
    sheets['failed_banks'] = pd.DataFrame(rows)
    if 'exit_banks' in RN.get('with_exits', {}):
        sheets['failed_banks_predictions'] = pd.DataFrame(RN['with_exits']['exit_banks'])

with pd.ExcelWriter('results_tables.xlsx') as w:
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name[:31])
print('results_tables.xlsx:', ', '.join(sheets))
