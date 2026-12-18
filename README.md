# Replication code: Does ESG Protect Banks When It Matters Most?

[![DOI](https://zenodo.org/badge/github/1502196633.svg)](https://doi.org/10.5281/zenodo.25389248)

This repository holds the code for the paper

> Bani Hani, M., Mujahed, M. M. A., Ba Awain, A. M., Al-Batayneh, R., and Mustafa, S. A. *Does ESG Protect Banks When It Matters Most? Explainable Machine Learning Evidence on Tail Risk.* Under review at *Humanities and Social Sciences Communications*.

The paper asks whether ESG scores, governance and controversies help predict the next-year tail risk of US banks (263 banks, 1,781 bank-years, 2002 to 2023). It uses gradient-boosted trees explained with SHAP values, panel regressions, crisis-window returns and tests of three competing views.

Contact: mbanihani089@gmail.com

## Data availability

**This repository contains code only. It contains no data.**

The paper uses three licensed sources:

| Data | Provider | Access |
|---|---|---|
| Compustat North America, Fundamentals Annual | S&P Global, through WRDS | Subscription |
| CRSP daily stock file and daily market indexes (CIZ, version 2) | CRSP, through WRDS | Subscription |
| ESG scores, board and pay items | Refinitiv (LSEG) ESG | Subscription |
| Daily risk-free rate (Fama-French daily factors) | Kenneth R. French Data Library | Public |

These data were obtained under RMIT University's institutional subscriptions during the first author's doctoral candidature ([Bani Hani 2025](https://doi.org/10.25439/RMT.28578674)). The licence agreements do not permit the authors to share the raw data, or extracts of them, with third parties, including journal editors and reviewers. Researchers with WRDS and LSEG subscriptions can download the same data and rebuild every data set in the paper with the code here.

Wharton Research Data Services (WRDS) was used in preparing this paper. Results are calculated based on data from CRSP, Center for Research in Security Prices (CRSP), The University of Chicago Booth School of Business.

## Files

| File | What it does |
|---|---|
| `ESG_Banks_Replication_Code.sas` | Builds the data: Compustat bank panel and CAMELS ratios, CRSP downside risk measures, Refinitiv ESG data, the merged estimation samples and crisis-window returns |
| `ESG_Banks_Replication_Code.py` | Runs the analysis: cross-fitted models, SHAP values, panel regressions, robustness tests, tables and figures |
| `requirements.txt` | Python package versions used for the paper |

Each code file starts with a full description of its parts, inputs and outputs.

## How to run

1. **Get the raw files** from WRDS and LSEG and place them as listed at the top of the SAS file.
2. **Run the SAS program.** Set `root` in Section 0 to your data folder and submit the whole file (about 1 to 2 hours). It writes `bank_m1.csv`, `bank_esg.csv` and `crisis_returns.csv` to `ROOT\analysis`.
3. **Install Python 3.13 and the packages:** `pip install -r requirements.txt`
4. **Run the Python program.** Set `DATA_FOLDER` near the top of the file to `ROOT\analysis`, then run

   ```
   python ESG_Banks_Replication_Code.py
   ```

   This takes about 3 to 4 hours on two cores. One step can be run on its own, for example `python ESG_Banks_Replication_Code.py panel`. All results go to `ROOT\analysis\results`; `results_tables.xlsx` has one sheet per table.

Random elements use fixed seeds, so results are reproducible up to small differences across library versions and operating systems.

## Where each result comes from

| Paper | Code |
|---|---|
| Table 2 (sample construction) | SAS, Section 4 |
| Tables 4 and 5, Figures 2 to 6 | Python, `report.py` part |
| Table 6 (crisis-window returns) | SAS, Section 5, and Python, `event.py` part |
| Table 7 (panel regressions) | Python, `panel.py` part |
| Table 8 (tests of the competing views) | Python, `mechanism.py` part |
| Table 11 (outliers) | Python, `outliers.py` part |
| Table 12 (timing, selection, size, reverse causality) | Python, `robust2.py` part |
| Tables 13 and 15 (equivalence tests, alternative ESG measures, matching, power) | Python, `robust3.py` part |
| Table 16 (sample composition) | Python, `sample_tests.py` part |

## How to cite the code

Bani Hani, M., Mujahed, M. M. A., Ba Awain, A. M., Al-Batayneh, R., and Mustafa, S. A. (2026). *Replication code for "Does ESG Protect Banks When It Matters Most? Explainable Machine Learning Evidence on Tail Risk"* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25389249

## Licence

The code is released under the MIT Licence (see `LICENSE`). The licence covers the code only, not the data it reads.
