/*####################################################################
  REPLICATION CODE (SAS), COMPLETE PROGRAM IN ONE FILE

  Paper   : Does ESG Protect Banks When It Matters Most? Explainable
            Machine Learning Evidence on Tail Risk
  Authors : Mohammad Bani Hani, Murad Mohammed Abdelhafez Mujahed,
            Ali Mohsin Ba Awain, Rafat Al-Batayneh, Saed Adnan Mustafa
  Journal : Humanities and Social Sciences Communications
  Contact : mbanihani089@gmail.com
  Version : December 2026

======================================================================
  DATA AVAILABILITY AND SHARING POLICY
======================================================================

  This file contains code only. It does not contain, and the authors
  do not distribute, any of the proprietary data used in the paper.

  1. Compustat North America (S&P Global) and the CRSP daily stock
     and index files (Center for Research in Security Prices) were
     obtained through Wharton Research Data Services (WRDS).
  2. ESG scores, board and pay items were obtained from Refinitiv
     (LSEG) ESG.
  3. These data were obtained under RMIT University's institutional
     subscriptions during the first author's doctoral candidature
     (Bani Hani 2025, https://doi.org/10.25439/RMT.28578674).

  The licence agreements for these databases do not permit the
  authors to share the raw data, or extracts of them, with third
  parties, including journal editors and reviewers. For this reason
  the raw data are not included in the supplementary files.
  Researchers with a subscription to WRDS and LSEG can obtain the
  same data directly from these providers and rebuild every data set
  in the paper with this program.

  The daily risk-free rate comes from the Fama-French daily factor
  file in the Kenneth R. French Data Library, which is publicly
  available at
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

  Shared with the paper: this SAS program, the Python program that
  produces all tables and figures, and a README file.

  Acknowledgement required by the data providers:
  Wharton Research Data Services (WRDS) was used in preparing this
  paper. Results are calculated based on data from CRSP, Center for
  Research in Security Prices (CRSP), The University of Chicago
  Booth School of Business.

======================================================================
  SOFTWARE
======================================================================

  SAS 9.4 (Base SAS and SAS/STAT). The Python part of the analysis
  (machine learning models, SHAP values, panel regressions,
  robustness tests, tables and figures) is in the folder "python"
  of the replication package and uses the CSV files written here.

======================================================================
  RAW FILES EXPECTED (names can be changed in Section 0)
======================================================================

  ROOT\stockprice.sas7bdat           CRSP CIZ (v2) daily stock file
  ROOT\MKTINFO.sas7bdat              CRSP CIZ (v2) daily market indexes
  ROOT\ccmxpf_lnkhist.sas7bdat       CRSP/Compustat link table (optional;
                                     without it the link uses 8-digit CUSIP)
  ROOT\COMPUSTA 2025\Bank.sas7bdat   Compustat Fundamentals Annual
  ROOT\ESG\esg.sas7bdat              Refinitiv ESG, long format
  ROOT\F-F_Research_Data_Factors_daily_CSV\FF_Factors_daily.csv

======================================================================
  HOW TO RUN
======================================================================

  1. Put the raw files in the folders listed above.
  2. Set ROOT in Section 0 to that folder.
  3. Submit the whole file. Run time is about 1 to 2 hours on a
     desktop PC, most of it in Sections 2 and 3.
  4. Run the Python programs (python run_all.py in folder "python").

  Sections 1 and 3 read the large raw files. After the first run they
  can be skipped if their outputs (comp.bank_panel and
  esg.esg_banks_wide) are unchanged.

======================================================================
  CONTENTS
======================================================================

  Section 0  Settings: folders, sample years, crisis windows
  Section 1  Compustat bank panel and CAMELS ratios
  Section 2  CRSP downside risk measures (VaR, expected shortfall,
             semi-deviation, LPM, downside beta, NCSKEW, DUVOL)
  Section 3  Refinitiv ESG data for banks
  Section 4  Merge of the three sources and estimation samples
             (writes bank_m1.csv and bank_esg.csv)
  Section 5  Bank stock returns in the crisis windows
             (GFC 2008 to 2009, COVID-19 2020, regional banks 2023;
             writes crisis_returns.csv)

  Main outputs used by the Python programs (folder ROOT\analysis):
    bank_m1.csv          full sample, fundamentals model
    bank_esg.csv         ESG sample (1,782 rows; the main samples drop
                         one short-window row, leaving the 1,781
                         bank-years of 263 banks reported in the paper)
    crisis_returns.csv   crisis-window returns
####################################################################*/



/*####################################################################
  SECTION 0.  SETTINGS
####################################################################*/

/*==================================================================
  00_config.sas  -  Settings shared by every program


  Change ROOT (and, if needed, the folder names below) to the
  location of the raw data on your computer. Nothing else in the
  SAS programs needs to be edited.
==================================================================*/

/*---- Folders --------------------------------------------------------*/
%let root     = C:\ESG_banks_data;   /* <<< CHANGE THIS to the folder with the raw files */
%let comp_dir = &root\COMPUSTA 2025;                    /* Compustat files            */
%let esg_dir  = &root\ESG;                              /* Refinitiv ESG files        */
%let out_dir  = &root\analysis;                         /* CSV files for Python       */
%let res_dir  = &out_dir\results;                       /* SAS output tables          */
%let ffcsv    = &root\F-F_Research_Data_Factors_daily_CSV\FF_Factors_daily.csv;

libname root "&root";
libname comp "&comp_dir";
libname esg  "&esg_dir";

/*---- Sample settings -----------------------------------------------*/
%let comp_first  = 1990;      /* first Compustat fiscal year (1989 used for lags) */
%let comp_last   = 2025;
%let crsp_first  = 1985;      /* first CRSP year                                  */
%let crsp_last   = 2025;
%let sample_first = 2002;     /* first fiscal year of the estimation samples      */
%let crisis_list = 2008, 2009, 2020, 2023;   /* crisis target years            */

/*---- Risk-measure settings -----------------------------------------*/
%let mindays_per_year = 120;  /* trading days per year of a risk window           */
%let mindays_last     = 20;   /* minimum days in the year a bank stops trading    */
%let minweeks         = 26;   /* weeks per year for crash-risk measures           */

/*---- Crisis windows for the event study (item: crisis returns) ------*/
/* name | first day | last day | fiscal year of ESG and controls          */
%let ev1 = GFC   15SEP2008 09MAR2009 2007;
%let ev2 = COVID 24FEB2020 23MAR2020 2019;
%let ev3 = SVB   08MAR2023 05MAY2023 2022;

options mprint nosymbolgen nomlogic validvarname = v7 compress = yes;

/* create the output folders if they do not exist */
data _null_;
  rc1 = dcreate("analysis", "&root");
  rc2 = dcreate("results",  "&out_dir");
run;

%put NOTE: Configuration loaded. ROOT = &root;


/*####################################################################
  SECTION 1.  COMPUSTAT BANK PANEL AND CAMELS RATIOS
####################################################################*/

/*==================================================================
  01_compustat_banks.sas  -  Compustat bank panel and CAMELS ratios

  Input : comp.Bank            Compustat North America Fundamentals
                               Annual (all firms, local copy)
  Output: comp.bank_compustat  banks only, one row per gvkey-fyear
          comp.bank_panel      ratios, winsorized at 1%/99% (_w)
          us_bank_panel.csv

  Banks : SIC 6020-6039 (commercial banks, savings institutions) and
          6712 (bank holding companies); historical SIC (SICH) first,
          header SIC when SICH is missing.
  Years : &comp_first-&comp_last (year before used only for lags).

  Several Compustat records may exist for one bank-year (FS and INDL
  templates). They are combined: each item is taken from the
  highest-priority record that reports it (STD, then FS, then D).
==================================================================*/

/*##################################################################
  PART 1. Keep banks only and save them (run once)
##################################################################*/

/*---- 1. Header SIC, name and state for every firm ------------------*/
data company;
  set comp.Bank (keep = gvkey conm state sic);
  sic_hdr = input(sic, ?? 4.);
  drop sic;
run;

proc sort data = company nodupkey;
  by gvkey;
run;

/*---- 2. Firms that are banks by header SIC --------------------------*/
data bank_ids;
  set company;
  if (6020 <= sic_hdr <= 6039) or sic_hdr = 6712;
  keep gvkey;
run;

/*---- 3. All rows of bank firms, 1989-2025, consolidated -------------*/
proc sql;
  create table funda_all as
  select *
  from comp.Bank
  where %eval(&comp_first - 1) <= fyear <= &comp_last
    and consol = 'C'
    and ( (6020 <= sich <= 6039) or sich = 6712
          or gvkey in (select gvkey from bank_ids) );
quit;

/*---- 4. Combine all rows of the same bank-year into one row ---------
   Best row (STD, FS bank format, domestic) wins; other rows only
   fill in values the best row is missing (keeps PLL, RLL, NCO).      */
data funda_all;
  set funda_all;
  priority = (datafmt = 'STD') * 4
           + (indfmt  = 'FS')  * 2
           + (popsrc  = 'D')   * 1;
run;

proc sort data = funda_all;
  by gvkey fyear priority;        /* best row comes last */
run;

data bank_combined;
  update funda_all (obs = 0) funda_all;   /* later non-missing values win */
  by gvkey fyear;
run;

/*---- 5. Add header SIC, keep banks only, save ------------------------*/
data comp.bank_compustat;
  merge bank_combined (in = a drop = sic) company;
  by gvkey;
  if a;
  sic = coalesce(sich, sic_hdr);
  if (6020 <= sic <= 6039) or sic = 6712;
  drop priority;
run;

/*---- 6. Quick check ----------------------------------------------*/
proc sql;
  title "Bank file saved: bank_compustat";
  select count(*)              as bank_years,
         count(distinct gvkey) as banks,
         min(fyear)            as first_year,
         max(fyear)            as last_year,
         count(ib)             as n_ib,
         count(pll)            as n_pll,
         count(rll)            as n_rll,
         count(nco)            as n_nco,
         count(npat)           as n_npat
  from comp.bank_compustat;
  title;
quit;

proc datasets lib = work nolist;
  delete funda_all bank_combined company bank_ids;
quit;


/*##################################################################
  PART 2. Bank ratios from the saved bank file only (every run)
##################################################################*/

/*---- 1. Load and sort the bank file ---------------------------------*/
proc sort data = comp.bank_compustat out = bank_data;
  by gvkey fyear;
run;

/*---- 2. Ratios ------------------------------------------------------*/
data bank_panel;
  set bank_data;
  by gvkey;

  /* any of these not in the file are created as blank (no error) */
  array need{*} at lt ceq seq che ch ivst ivao tdst lntal lst rect
                intan dptc dpdc idit initb xint niint nopi xopr xsga xlr
                revt ib ni dvc pll pcl rll clrll npat npaore nco chgo
                capr1 capr2 capr3 csho prcc_f mkvalt;

  /* building blocks */
  netinc = coalesce(ni, ib);                  /* ni almost empty -> ib */
  intinc = coalesce(idit, initb);             /* interest income       */

  loans = lntal;                              /* total loans           */
  if missing(loans) and lst > 0 then loans = lst;
  if missing(loans) then loans = rect;

  provision = coalesce(pll, pcl);             /* PCL = post-2020 name  */
  reserve   = rll;
  if missing(reserve) and clrll > 0 then reserve = clrll;
  chargeoff = coalesce(-nco, chgo);           /* NCO is stored negative */

  cash       = coalesce(che, ch);
  secur      = sum(ivst, ivao, tdst);
  liq_assets = sum(cash, secur);
  equity     = coalesce(ceq, seq);
  mktcap     = coalesce(mkvalt, csho * prcc_f);

  /* non-interest income = total revenue - interest income
     (NOPI is non-operating income, not bank fee income)               */
  nonint_inc = revt - intinc;
  if nonint_inc < 0 then nonint_inc = .;
  oper_inc   = niint + nonint_inc;

  /* non-interest expense: XOPR for banks includes interest expense
     and provisions, so both are taken out                            */
  nonint_exp = xopr - xint - coalesce(provision, 0);
  if nonint_exp <= 0 then nonint_exp = .;
  oper_exp   = nonint_exp;

  /* lagged values: same bank AND the year before only */
  lag_fyear = lag(fyear);
  lag_at    = lag(at);
  lag_loans = lag(loans);
  lag_dep   = lag(dptc);
  if first.gvkey or fyear - lag_fyear ne 1 then do;
    lag_at = .; lag_loans = .; lag_dep = .;
  end;
  avg_at = mean(at, lag_at);

  /* Profitability */
  if not missing(netinc)     and avg_at   > 0 then roa           = netinc / avg_at;
  if not missing(netinc)     and equity   > 0 then roe           = netinc / equity;
  if not missing(niint)      and avg_at   > 0 then nim           = niint / avg_at;
  if not missing(intinc)     and at       > 0 then yield_assets  = intinc / at;
  if not missing(xint)       and dptc     > 0 then cost_of_funds = xint / dptc;
  if not missing(nonint_inc) and oper_inc > 0 then nonint_share  = nonint_inc / oper_inc;
  if not missing(dvc)        and netinc   > 0 then payout        = dvc / netinc;

  /* Efficiency */
  if not missing(oper_exp)   and oper_inc > 0 then cir           = oper_exp / oper_inc;
  if not missing(xlr)        and oper_exp > 0 then staff_share   = xlr / oper_exp;
  if not missing(oper_exp)   and at       > 0 then nonint_exp_ta = oper_exp / at;

  /* Capital and leverage */
  if not missing(equity)     and at       > 0 then eq_ta         = equity / at;
  if not missing(at)         and equity   > 0 then leverage      = at / equity;
  tier1 = capr1;  tier2 = capr2;  total_capital = capr3;
  if not missing(intan)      and at       > 0 then intang_ta     = intan / at;

  /* Asset quality */
  if not missing(provision)  and loans    > 0 then llp           = provision / loans;
  if not missing(reserve)    and loans    > 0 then reserve_ratio = reserve / loans;
  if not missing(npat)       and loans    > 0 then npl           = npat / loans;
  if not missing(npat)       and at       > 0 then npa_ta        = npat / at;
  if not missing(reserve)    and npat     > 0 then coverage      = reserve / npat;
  if not missing(chargeoff)  and loans    > 0 then nco_ratio     = chargeoff / loans;
  if not missing(npaore)     and at       > 0 then oreo_ta       = npaore / at;

  /* Liquidity and funding */
  if not missing(cash)       and at       > 0 then cash_ta       = cash / at;
  if not missing(secur)      and at       > 0 then secur_ta      = secur / at;
  if not missing(liq_assets) and at       > 0 then liqa          = liq_assets / at;
  if not missing(loans)      and at       > 0 then loans_ta      = loans / at;
  if not missing(loans)      and dptc     > 0 then ltd           = loans / dptc;
  if not missing(dptc)       and lt       > 0 then dep_share     = dptc / lt;
  if not missing(dptc)       and lt       > 0 then wholesale     = (lt - dptc) / lt;
  if not missing(dpdc)       and dptc     > 0 then demand_share  = dpdc / dptc;

  /* Growth */
  if lag_loans > 0 then loan_growth  = loans / lag_loans - 1;
  if lag_dep   > 0 then dep_growth   = dptc / lag_dep - 1;
  if lag_at    > 0 then asset_growth = at / lag_at - 1;

  /* Size and market */
  if at > 0 then size = log(at);
  if not missing(mktcap)     and equity   > 0 then mtb           = mktcap / equity;

  /* keep &comp_first onward (the year before is needed only for lags) */
  if fyear >= &comp_first;

  drop lag_fyear;
run;

/*---- 3. Winsorize ratios at 1% and 99% (new columns end in _w) -------*/
proc univariate data = bank_panel noprint;
  var roa roe nim yield_assets cost_of_funds nonint_share cir payout
      staff_share nonint_exp_ta eq_ta leverage intang_ta llp reserve_ratio
      npl npa_ta coverage nco_ratio oreo_ta cash_ta secur_ta liqa loans_ta
      ltd dep_share wholesale demand_share loan_growth dep_growth
      asset_growth mtb;
  output out = cutoffs pctlpts = 1 99
         pctlpre = roa_ roe_ nim_ yield_assets_ cost_of_funds_ nonint_share_
                   cir_ payout_ staff_share_ nonint_exp_ta_ eq_ta_ leverage_
                   intang_ta_ llp_ reserve_ratio_ npl_ npa_ta_ coverage_
                   nco_ratio_ oreo_ta_ cash_ta_ secur_ta_ liqa_ loans_ta_ ltd_
                   dep_share_ wholesale_ demand_share_ loan_growth_
                   dep_growth_ asset_growth_ mtb_;
run;

data bank_panel;
  if _n_ = 1 then set cutoffs;
  set bank_panel;

  array arr_raw{*} roa roe nim yield_assets cost_of_funds nonint_share cir payout
                   staff_share nonint_exp_ta eq_ta leverage intang_ta llp
                   reserve_ratio npl npa_ta coverage nco_ratio oreo_ta cash_ta
                   secur_ta liqa loans_ta ltd dep_share wholesale demand_share
                   loan_growth dep_growth asset_growth mtb;
  array arr_p1{*}  roa_1 roe_1 nim_1 yield_assets_1 cost_of_funds_1
                   nonint_share_1 cir_1 payout_1 staff_share_1 nonint_exp_ta_1
                   eq_ta_1 leverage_1 intang_ta_1 llp_1 reserve_ratio_1 npl_1
                   npa_ta_1 coverage_1 nco_ratio_1 oreo_ta_1 cash_ta_1
                   secur_ta_1 liqa_1 loans_ta_1 ltd_1 dep_share_1
                   wholesale_1 demand_share_1 loan_growth_1 dep_growth_1
                   asset_growth_1 mtb_1;
  array arr_p99{*} roa_99 roe_99 nim_99 yield_assets_99 cost_of_funds_99
                   nonint_share_99 cir_99 payout_99 staff_share_99
                   nonint_exp_ta_99 eq_ta_99 leverage_99 intang_ta_99 llp_99
                   reserve_ratio_99 npl_99 npa_ta_99 coverage_99
                   nco_ratio_99 oreo_ta_99 cash_ta_99 secur_ta_99 liqa_99
                   loans_ta_99 ltd_99 dep_share_99 wholesale_99
                   demand_share_99 loan_growth_99 dep_growth_99
                   asset_growth_99 mtb_99;
  array arr_w{*}   roa_w roe_w nim_w yield_assets_w cost_of_funds_w
                   nonint_share_w cir_w payout_w staff_share_w nonint_exp_ta_w
                   eq_ta_w leverage_w intang_ta_w llp_w reserve_ratio_w npl_w
                   npa_ta_w coverage_w nco_ratio_w oreo_ta_w cash_ta_w
                   secur_ta_w liqa_w loans_ta_w ltd_w dep_share_w
                   wholesale_w demand_share_w loan_growth_w dep_growth_w
                   asset_growth_w mtb_w;

  do k_w = 1 to dim(arr_raw);
    arr_w{k_w} = arr_raw{k_w};
    if not missing(arr_raw{k_w}) then do;
      if not missing(arr_p1{k_w})  and arr_raw{k_w} < arr_p1{k_w}  then arr_w{k_w} = arr_p1{k_w};
      if not missing(arr_p99{k_w}) and arr_raw{k_w} > arr_p99{k_w} then arr_w{k_w} = arr_p99{k_w};
    end;
  end;

  drop k_w roa_1--mtb_99;
run;

/*---- 4. Checks ------------------------------------------------------*/
proc freq data = bank_panel;     /* banks per year */
  tables fyear / nocum;
run;

proc means data = bank_panel n nmiss mean p1 p50 p99;
  var at size tier1 total_capital
      roa_w roe_w nim_w yield_assets_w cost_of_funds_w nonint_share_w cir_w
      nonint_exp_ta_w eq_ta_w leverage_w llp_w reserve_ratio_w npl_w npa_ta_w
      coverage_w nco_ratio_w cash_ta_w secur_ta_w liqa_w loans_ta_w ltd_w
      dep_share_w wholesale_w loan_growth_w dep_growth_w asset_growth_w mtb_w;
run;

/*---- 5. Save ----------------------------------------------------------*/
data comp.bank_panel;
  set bank_panel;
run;

proc export data = bank_panel
            outfile = "&comp_dir\us_bank_panel.csv"
            dbms = csv replace;
run;


/*####################################################################
  SECTION 2.  CRSP DOWNSIDE RISK MEASURES
####################################################################*/

/*==================================================================
  02_crsp_downside_risk.sas  -  Market-based downside risk of US banks

  Input : root.stockprice   CRSP CIZ (v2) daily stock file
          root.MKTINFO      CRSP CIZ daily market indexes
          &ffcsv            Fama-French daily factors (risk-free rate)
  Output: root.stock_banks_1985, root.mktinfo_1985   reduced CRSP files
          root.bank_last_trade                       last trading date
          root.downside_risk_all                     key: permno year

  Common shares (share type NS, EQTY, COM, US incorporated, ACOR/CORP)
  on NYSE, NYSE American or NASDAQ with SIC 6020-6039 or 6712.

  Measures over windows of 1, 3 and 5 years ending in year t:
  VaR and expected shortfall (5%, 1%), semi-deviation, LPM2, maximum
  drawdown (raw returns); CAPM, Dimson, downside and upside beta
  (Ang, Chen and Xing 2006), coskewness, cokurtosis, idiosyncratic
  volatility (excess returns). Weekly NCSKEW, DUVOL and CRASH (Chen,
  Hong and Stein 2001; Hutton, Marcus and Tehranian 2009).

  Windows need &mindays_per_year trading days per year. In the year a
  bank stops trading, 1-year measures need only &mindays_last days
  (flag short_window_1y), so failed banks stay in the sample.
==================================================================*/

/*---- 1. Reduced CRSP files: banks, &crsp_first onward ------------------
  Built from the raw CRSP files when they are in &root. If the raw files
  have been moved away, the reduced files from an earlier run are used. */
%macro reduce_crsp;
  %if %sysfunc(exist(root.stockprice)) %then %do;
    data root.stock_banks_1985;
      set root.stockprice;
      where dlycaldt >= "01jan&crsp_first"d;
      sic_n = input(vvalue(siccd), ?? 8.);
      if (6020 <= sic_n <= 6039) or sic_n = 6712;
      drop sic_n;
    run;
  %end;
  %else %if %sysfunc(exist(root.stock_banks_1985)) %then
    %put NOTE: root.stockprice not found. Using the existing root.stock_banks_1985.;
  %else %put ERROR: Neither root.stockprice nor root.stock_banks_1985 is in &root..;

  %if %sysfunc(exist(root.MKTINFO)) %then %do;
    data root.mktinfo_1985;
      set root.MKTINFO;
      where dlycaldt >= "01jan&crsp_first"d;
    run;
  %end;
  %else %if %sysfunc(exist(root.mktinfo_1985)) %then
    %put NOTE: root.MKTINFO not found. Using the existing root.mktinfo_1985.;
  %else %put ERROR: Neither root.MKTINFO nor root.mktinfo_1985 is in &root..;
%mend reduce_crsp;
%reduce_crsp;

/*------------------------------------------------------------------
  Macro 1. Fama-French daily factors (Ken French CSV, values in %)
------------------------------------------------------------------*/
%macro ff_import;

  proc import datafile = "&ffcsv"
              out = _ffraw
              dbms = csv
              replace;
    getnames = no;
    guessingrows = max;
  run;

  data ff;
    set _ffraw;
    length d $20;
    d = strip(vvalue(var1));
    if length(d) = 8 and notdigit(trim(d)) = 0;
    date  = input(d, yymmdd8.);
    mktrf = input(strip(vvalue(var2)), ?? best32.) / 100;
    smb   = input(strip(vvalue(var3)), ?? best32.) / 100;
    hml   = input(strip(vvalue(var4)), ?? best32.) / 100;
    rf    = input(strip(vvalue(var5)), ?? best32.) / 100;
    if missing(date) or missing(rf) then delete;
    format date yymmdd10.;
    keep date mktrf smb hml rf;
  run;

  proc sort data = ff nodupkey;
    by date;
  run;

  proc sql;
    title "Fama-French daily factors";
    select count(*) as days,
           min(date) format = yymmdd10. as first_day,
           max(date) format = yymmdd10. as last_day,
           mean(rf) as mean_rf
    from ff;
    title;
  quit;

  proc datasets lib = work nolist;
    delete _ffraw;
  quit;
%mend ff_import;


/*------------------------------------------------------------------
  Macro 2. Daily bank returns, market, excess returns
------------------------------------------------------------------*/
%macro prep_data(startyr = &crsp_first, endyr = &crsp_last);

  data _stock;
    set root.stock_banks_1985 (keep = permno dlycaldt dlyret dlycap siccd
                                        sharetype securitytype securitysubtype
                                        usincflg issuertype primaryexch);
    where "01jan&startyr"d <= dlycaldt <= "31dec&endyr"d;
    if sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM'
       and usincflg = 'Y' and issuertype in ('ACOR', 'CORP');
    if primaryexch in ('N', 'A', 'Q');
    if not missing(dlyret);
    date  = dlycaldt;
    ret   = dlyret;
    mcap  = dlycap;
    sic_n = input(vvalue(siccd), ?? 8.);
    keep permno date ret mcap sic_n;
    rename sic_n = siccd;
  run;

  proc sort data = _stock nodupkey;
    by permno date;
  run;

  data _mkt;
    set root.mktinfo_1985 (keep = dlycaldt vwretd);
    where "01jan&startyr"d <= dlycaldt <= "31dec&endyr"d;
    date = dlycaldt;
    keep date vwretd;
  run;

  proc sort data = _mkt nodupkey;
    by date;
  run;

  proc sql;
    create table _mktff as
    select a.date, a.vwretd, b.rf, a.vwretd - b.rf as mkt_ex
    from _mkt as a inner join ff as b
    on a.date = b.date
    order by date;
  quit;

  data mkt_daily;
    merge _mktff
          _mktff (firstobs = 2 keep = mkt_ex rename = (mkt_ex = mkt_lead));
    mkt_lag = lag(mkt_ex);
    year    = year(date);
  run;

  proc sql;
    create table daily as
    select a.permno, a.date, year(a.date) as year,
           a.ret, a.ret - b.rf as exret,
           b.mkt_ex, b.mkt_lag, b.mkt_lead, a.mcap, a.siccd
    from _stock as a inner join mkt_daily as b
    on a.date = b.date
    order by permno, date;
  quit;

  proc sql;
    title "Market days matched with Fama-French";
    select count(*) as market_days,
           min(date) format = yymmdd10. as first_day,
           max(date) format = yymmdd10. as last_day
    from mkt_daily;

    title "Daily bank file: &startyr-&endyr";
    select count(*) as bank_days, count(distinct permno) as banks,
           min(date) format = yymmdd10. as first_day,
           max(date) format = yymmdd10. as last_day
    from daily;
    title;
  quit;

  proc datasets lib = work nolist;
    delete _stock _mkt _mktff;
  quit;
%mend prep_data;



/*------------------------------------------------------------------
  Macro 3a. Last trading date of every bank
  A bank whose last trading day comes before the end of the CRSP file
  stopped trading (failure, acquisition or delisting). CRSP CIZ daily
  returns include the delisting return on the last day.
------------------------------------------------------------------*/
%macro last_trade;

  proc sql noprint;
    select max(date) into :crsp_end trimmed from mkt_daily;

    create table root.bank_last_trade as
    select permno,
           max(date)                  as last_date format = yymmdd10.,
           year(calculated last_date) as last_year
    from daily
    group by permno
    having calculated last_date < &crsp_end
    order by permno;

    create table _lastyr as
    select permno, last_year as endyr
    from root.bank_last_trade;
  quit;

%mend last_trade;

/*------------------------------------------------------------------
  Macro 3. All measures over a rolling W-year window (t-W+1 to t)
------------------------------------------------------------------*/
%macro dr_window(w = 1);

  proc sql;
    create table _anch as
    select distinct permno, year as endyr from daily;

    create table _mwin as
    select a.endyr, mean(b.mkt_ex) as mu_m
    from (select distinct year as endyr from mkt_daily) as a, mkt_daily as b
    where b.year between a.endyr - &w + 1 and a.endyr
    group by a.endyr;
  quit;

  data _xs;
    if _n_ = 1 then do;
      declare hash h(dataset: '_anch');
      h.defineKey('permno', 'endyr');
      h.defineDone();
    end;
    set daily;
    endyr = .;
    do k = 0 to &w - 1;
      endyr = year + k;
      if h.check() = 0 then output;
    end;
    drop k;
  run;

  proc sort data = _xs;
    by permno endyr date;
  run;

  /* (a0) trading days in each calendar year of the window */
  proc sql;
    create table _ny as
    select permno, endyr, count(*) as n_years, min(nd) as min_days_yr
    from (select permno, endyr, year, count(*) as nd
          from _xs group by permno, endyr, year)
    group by permno, endyr
    order by permno, endyr;
  quit;

  /* (a) distribution of raw returns */
  proc means data = _xs noprint;
    by permno endyr;
    var ret;
    output out = _dist (drop = _type_ _freq_)
           n = n_days mean = mean_ret std = sd_ret skew = skew_ret
           p1 = p1 p5 = p5;
  run;

  /* (b) CAPM moments on excess returns */
  proc sql;
    create table _m1 as
    select permno, endyr,
           mean(exret)  as a,
           mean(mkt_ex) as b,
           mean(exret*mkt_ex) - mean(exret)*mean(mkt_ex) as cov_m,
           mean(mkt_ex*mkt_ex) - mean(mkt_ex)**2           as var_m
    from _xs
    group by permno, endyr
    order by permno, endyr;
  quit;

  data _m1;
    set _m1;
    if var_m > 0 then beta = cov_m / var_m;
  run;

  /* (c) tail, ACX conditional moments, coskewness */
  proc sql;
    create table _m2 as
    select x.permno, x.endyr,
           sqrt(mean((min(x.ret - d.mean_ret, 0))**2))                   as semidev,
           sqrt(mean((min(x.ret, 0))**2))                                as lpm2,
           mean(case when x.ret <= d.p5 then x.ret else . end)           as es5,
           mean(case when x.ret <= d.p1 then x.ret else . end)           as es1,
           sum(x.mkt_ex < w.mu_m)                                        as n_down,
           sum(x.mkt_ex > w.mu_m)                                        as n_up,
           mean(case when x.mkt_ex < w.mu_m then x.exret else . end)          as ad,
           mean(case when x.mkt_ex < w.mu_m then x.mkt_ex else . end)         as bd,
           mean(case when x.mkt_ex < w.mu_m then x.exret*x.mkt_ex else . end) as xyd,
           mean(case when x.mkt_ex < w.mu_m then x.mkt_ex**2 else . end)      as y2d,
           mean(case when x.mkt_ex < w.mu_m then x.exret**2 else . end)       as x2d,
           mean(case when x.mkt_ex > w.mu_m then x.exret else . end)          as au,
           mean(case when x.mkt_ex > w.mu_m then x.mkt_ex else . end)         as bu,
           mean(case when x.mkt_ex > w.mu_m then x.exret*x.mkt_ex else . end) as xyu,
           mean(case when x.mkt_ex > w.mu_m then x.mkt_ex**2 else . end)      as y2u,
           mean(case when x.mkt_ex > w.mu_m then x.exret**2 else . end)       as x2u,
           mean(((x.exret - m.a) - m.beta*(x.mkt_ex - m.b)) * (x.mkt_ex - m.b)**2) as c2,
           mean(((x.exret - m.a) - m.beta*(x.mkt_ex - m.b))**2)                    as e2,
           mean(((x.exret - m.a) - m.beta*(x.mkt_ex - m.b)) * (x.mkt_ex - m.b)**3) as c3
    from _xs as x
         inner join _dist as d on x.permno = d.permno and x.endyr = d.endyr
         inner join _m1   as m on x.permno = m.permno and x.endyr = m.endyr
         inner join _mwin as w on x.endyr  = w.endyr
    group by x.permno, x.endyr
    order by x.permno, x.endyr;
  quit;

  /* (d) Dimson market model */
  proc reg data = _xs noprint
           outest = _dim (keep = permno endyr _rmse_ mkt_lag mkt_ex mkt_lead
                          rename = (mkt_lag = b_l mkt_ex = b_0 mkt_lead = b_f
                                    _rmse_ = idio_sd));
    by permno endyr;
    model exret = mkt_lag mkt_ex mkt_lead;
  run;
  quit;

  /* (e) maximum drawdown and cumulative return */
  data _mdd;
    set _xs;
    by permno endyr;
    retain idx peak mdd;
    if first.endyr then do; idx = 1; peak = 1; mdd = 0; end;
    idx  = idx * (1 + ret);
    peak = max(peak, idx);
    mdd  = min(mdd, idx / peak - 1);
    if last.endyr then do;
      cum_ret = idx - 1;
      output;
    end;
    keep permno endyr mdd cum_ret;
  run;

  /* (f) combine and save as dr_&w */
  data dr_&w;
    if _n_ = 1 then do;               /* bank-years in which trading stops */
      declare hash L(dataset: '_lastyr');
      L.defineKey('permno', 'endyr');
      L.defineDone();
    end;
    merge _dist _m1 (keep = permno endyr beta var_m) _m2 _dim _mdd _ny;
    by permno endyr;

    /* At least &mindays_per_year days per year of the window. Exception
       (1-year window only): the year in which a bank stops trading
       (failure, acquisition, delisting) needs only &mindays_last days,
       so failed banks are not dropped from the sample.               */
    short_window = 0;
    if n_years < &w or min_days_yr < &mindays_per_year then do;
      if &w = 1 and L.check() = 0 and n_days >= &mindays_last then short_window = 1;
      else delete;
    end;
    min_du = ifn(short_window = 1, 5, 20);   /* down/up market days for betas */

    vol_ann      = sd_ret  * sqrt(252);
    semidev_ann  = semidev * sqrt(252);
    idio_vol_ann = idio_sd * sqrt(252);
    var5_loss = -p5;   var1_loss = -p1;
    es5_loss  = -es5;  es1_loss  = -es1;
    mdd_loss  = -mdd;
    beta_dimson = b_l + b_0 + b_f;

    if n_down >= min_du then do;
      cvd = xyd - ad*bd;  vmd = y2d - bd**2;  vid = x2d - ad**2;
      if vmd > 0 then beta_down = cvd / vmd;
      if vmd > 0 and vid > 0 then corr_down = cvd / sqrt(vmd*vid);
    end;
    if n_up >= min_du then do;
      cvu = xyu - au*bu;  vmu = y2u - bu**2;  viu = x2u - au**2;
      if vmu > 0 then beta_up = cvu / vmu;
      if vmu > 0 and viu > 0 then corr_up = cvu / sqrt(vmu*viu);
    end;
    if nmiss(beta_down, beta) = 0 then rel_beta_down = beta_down - beta;
    if nmiss(beta_up,   beta) = 0 then rel_beta_up   = beta_up   - beta;

    if e2 > 0 and var_m > 0 then do;
      coskew = c2 / (sqrt(e2) * var_m);
      cokurt = c3 / (sqrt(e2) * var_m**1.5);
    end;

    year = endyr;
    keep permno year n_days n_down mean_ret cum_ret vol_ann skew_ret
         semidev_ann lpm2 var5_loss es5_loss var1_loss es1_loss mdd_loss
         beta beta_down beta_up rel_beta_down rel_beta_up corr_down corr_up
         coskew cokurt idio_vol_ann beta_dimson short_window;
    rename n_days = n_days_&w.y           n_down = n_down_&w.y
           short_window = short_window_&w.y
           mean_ret = mean_ret_&w.y       cum_ret = cum_ret_&w.y
           vol_ann = vol_ann_&w.y         skew_ret = skew_ret_&w.y
           semidev_ann = semidev_ann_&w.y lpm2 = lpm2_&w.y
           var5_loss = var5_loss_&w.y     es5_loss = es5_loss_&w.y
           var1_loss = var1_loss_&w.y     es1_loss = es1_loss_&w.y
           mdd_loss = mdd_loss_&w.y       beta = beta_&w.y
           beta_down = beta_down_&w.y     beta_up = beta_up_&w.y
           rel_beta_down = rel_beta_down_&w.y
           rel_beta_up = rel_beta_up_&w.y
           corr_down = corr_down_&w.y     corr_up = corr_up_&w.y
           coskew = coskew_&w.y           cokurt = cokurt_&w.y
           idio_vol_ann = idio_vol_ann_&w.y
           beta_dimson = beta_dimson_&w.y;
  run;

  proc means data = dr_&w n mean p50;
    var es5_loss_&w.y beta_&w.y beta_down_&w.y;
  run;

  proc datasets lib = work nolist;
    delete _anch _mwin _xs _ny _dist _m1 _m2 _dim _mdd;
  quit;
%mend dr_window;


/*------------------------------------------------------------------
  Macro 4. Weekly crash risk (weeks Thursday-Wednesday)
------------------------------------------------------------------*/
%macro crash_weekly(minweeks = 26);

  %local nbw;

  proc sql;
    create table _mw as
    select date - mod(weekday(date) - 5 + 7, 7) as wk,
           exp(sum(log(1 + vwretd))) - 1 as mkt_w,
           exp(sum(log(1 + rf)))     - 1 as rf_w
    from mkt_daily
    group by calculated wk
    order by wk;
  quit;

  data _mw;
    set _mw;
    mkt_xw = mkt_w - rf_w;
  run;

  data _mw2;
    merge _mw
          _mw (firstobs = 2 keep = mkt_xw rename = (mkt_xw = f1))
          _mw (firstobs = 3 keep = mkt_xw rename = (mkt_xw = f2));
    l1 = lag(mkt_xw);
    l2 = lag2(mkt_xw);
  run;

  proc sql;
    create table _bw as
    select permno,
           date - mod(weekday(date) - 5 + 7, 7) as wk,
           exp(sum(log(max(1 + ret, 1e-8)))) - 1 as rw,
           count(ret) as ndays
    from daily
    group by permno, calculated wk;

    create table _bw2 as
    select a.permno, a.wk, year(a.wk + 6) as year,
           a.rw - b.rf_w as rxw, b.l2, b.l1, b.mkt_xw, b.f1, b.f2
    from _bw as a inner join _mw2 as b
    on a.wk = b.wk
    where a.ndays >= 2;

    create table _bw3 as
    select *
    from _bw2
    group by permno, year
    having count(rxw) >= &minweeks
    order by permno, year, wk;

    select count(*) into :nbw trimmed from _bw3;
  quit;

  /* safeguard: no bank-year with enough weeks -> empty crash file */
  %if &nbw = 0 %then %do;
    %put WARNING: No bank-year has &minweeks weeks of data. Crash file is empty.;
    data crash;
      length permno year n_weeks ncskew duvol crash jump count
             n_crash n_jump sigma ret_w 8;
      stop;
    run;
    proc datasets lib = work nolist;
      delete _mw _mw2 _bw _bw2 _bw3;
    quit;
    %return;
  %end;

  proc reg data = _bw3 noprint;
    by permno year;
    model rxw = l2 l1 mkt_xw f1 f2;
    output out = _cr r = e;
  run;
  quit;

  data _cr;
    set _cr;
    if not missing(e) and e > -1 then W = log(1 + e);
  run;

  proc sql;
    create table _crs as
    select permno, year, count(W) as n, mean(W) as wm, std(W) as wsd
    from _cr
    group by permno, year;

    create table _crash as
    select c.permno, c.year, s.n, s.wsd as sigma, s.wm as ret_w,
           sum((c.W - s.wm)**3)                                       as s3,
           sum((c.W - s.wm)**2)                                       as s2,
           sum(case when c.W <  s.wm then (c.W - s.wm)**2 else 0 end) as s_dn,
           sum(case when c.W >= s.wm then (c.W - s.wm)**2 else 0 end) as s_up,
           sum(c.W <  s.wm)                                           as n_dn,
           sum(c.W >= s.wm)                                           as n_up,
           sum(c.W < s.wm - 3.09*s.wsd)                               as n_crash,
           sum(c.W > s.wm + 3.09*s.wsd)                               as n_jump
    from _cr as c inner join _crs as s
    on c.permno = s.permno and c.year = s.year
    where not missing(c.W)
    group by c.permno, c.year, s.n, s.wsd, s.wm
    order by permno, year;
  quit;

  data crash;
    set _crash;
    if n > 2 and s2 > 0 then
      ncskew = -(n * (n-1)**1.5 * s3) / ((n-1) * (n-2) * s2**1.5);
    if n_dn > 1 and n_up > 1 and s_dn > 0 and s_up > 0 then
      duvol = log(((n_up - 1) * s_dn) / ((n_dn - 1) * s_up));
    crash = (n_crash > 0);
    jump  = (n_jump  > 0);
    count = n_crash - n_jump;
    rename n = n_weeks;
    keep permno year n ncskew duvol crash jump count n_crash n_jump sigma ret_w;
  run;

  proc means data = crash n mean;
    var ncskew duvol crash count;
  run;

  proc datasets lib = work nolist;
    delete _mw _mw2 _bw _bw2 _bw3 _cr _crs _crash;
  quit;
%mend crash_weekly;


/*------------------------------------------------------------------
  Macro 5. Run everything and combine
  Stops early if the FF file or the daily bank file is empty.
------------------------------------------------------------------*/
%macro run_all(startyr = &crsp_first, endyr = &crsp_last);

  %local nff ndaily;

  %ff_import;

  proc sql noprint;
    select count(*) into :nff trimmed from ff;
  quit;
  %if &nff = 0 %then %do;
    %put ERROR: The FF file was read but has 0 rows. Check the CSV format.;
    %return;
  %end;

  %prep_data(startyr = &startyr, endyr = &endyr);

  proc sql noprint;
    select count(*) into :ndaily trimmed from daily;
  quit;
  %if &ndaily = 0 %then %do;
    %put ERROR: The daily bank file is empty. CRSP and FF dates do not match.;
    %return;
  %end;

  %last_trade;
  %dr_window(w = 1);
  %dr_window(w = 3);
  %dr_window(w = 5);
  %crash_weekly(minweeks = &minweeks);

  data _ye;
    set daily (keep = permno year mcap siccd);
    by permno year;
    if last.year;
    if mcap > 0 then log_mcap = log(mcap);
    keep permno year log_mcap siccd;
  run;

  data root.downside_risk_all;
    merge dr_1 (in = a) dr_3 dr_5 crash _ye
          root.bank_last_trade (keep = permno last_year last_date
                                rename = (last_year = year) in = lt);
    by permno year;
    if a;
    last_trade_year = lt;                                  /* trading stops this year */
    distress_exit   = (lt and . < cum_ret_1y <= -0.5);     /* lost half its value     */
    label short_window_1y = "1-year risk from fewer than &mindays_per_year days (last trading year)"
          last_trade_year = "Bank stops trading in this year"
          distress_exit   = "Stops trading after losing 50% or more in its last year";
  run;

  proc sql;
    title "Bank-years in the last trading year";
    select year,
           sum(last_trade_year)  as stop_trading,
           sum(short_window_1y)  as short_window,
           sum(distress_exit)    as distress_exit
    from root.downside_risk_all
    group by year
    having calculated stop_trading > 0;
    title;
  quit;

  proc sql;
    title "Downside risk file: &startyr-&endyr";
    select count(*) as bank_years, count(distinct permno) as banks,
           min(year) as first_year, max(year) as last_year
    from root.downside_risk_all;
    title;
  quit;

  proc means data = root.downside_risk_all n mean p1 p50 p99;
    var es5_loss_1y var5_loss_1y semidev_ann_1y mdd_loss_1y beta_1y
        beta_down_1y rel_beta_down_1y coskew_1y idio_vol_ann_1y
        es5_loss_3y es5_loss_5y beta_down_5y ncskew duvol crash;
  run;

%mend run_all;

/*---- Run -----------------------------------------------------------------*/
%run_all(startyr = &crsp_first, endyr = &crsp_last);


/*####################################################################
  SECTION 3.  REFINITIV ESG DATA FOR BANKS
####################################################################*/

/*==================================================================
  03_esg_banks.sas  -  Refinitiv (LSEG) ESG data for US banks

  Input : esg.esg              Refinitiv ESG (long format: one row per
                               company, fiscal year and data item)
          comp.bank_panel      for bank CUSIPs
  Output: esg.esg_banks        banks only, long format
          esg.esg_banks_wide   one row per company-year, one column
                               per item (f<FIELDID>, labelled)
          esg.esg_item_list    dictionary of items
          esg.esg_grade_check  source of the scores (numeric or grade)

  Banks : CUSIP in the Compustat bank panel, or SIC 602x/603x/6712.
  Scores: the numeric score (VALUESCORE) is used where available;
          otherwise the midpoint of the letter grade (D- = 1 ... A+ = 12)
          on a 0-100 scale, (g - 0.5) / 12 * 100. TRUE/FALSE items are
          coded 1/0.
==================================================================*/

/*##################################################################
  PART 1. Banks only (the full ESG file is very large)
##################################################################*/

/*---- 1. CUSIPs of the banks in the Compustat bank panel ------------*/
proc sql;
  create table _bankcus as
  select distinct substr(strip(cusip), 1, 8) as cusip8 length = 8
  from comp.bank_panel
  where not missing(cusip);
quit;

/*---- 2. Keep bank rows only (all columns, all items) --------------*/
data esg.esg_banks;
  if _n_ = 1 then do;
    declare hash h(dataset: '_bankcus');
    h.defineKey('cusip8');
    h.defineDone();
  end;
  length cusip8 $8;

  set esg.esg;

  cusip8 = substr(strip(cusip), 1, 8);
  sic_bank = (substr(siccode, 1, 3) in ('602', '603') or strip(siccode) = '6712');

  if sic_bank = 1 or h.check() = 0;

  drop sic_bank;
run;

/*---- 3. Checks --------------------------------------------------------*/
proc sql;
  title "ESG file: all firms vs banks only";
  select 'All firms' as file,
         count(*) as rows format = comma15.,
         count(distinct orgpermid) as companies format = comma10.
  from esg.esg
  union all
  select 'Banks only',
         count(*), count(distinct orgpermid)
  from esg.esg_banks;

  title "Banks only: years and items";
  select min(year) as first_year, max(year) as last_year,
         count(distinct fieldid) as items
  from esg.esg_banks;
  title;
quit;

proc datasets lib = work nolist;
  delete _bankcus;
quit;

/*##################################################################
  PART 2. Long to wide: one row per bank-year
##################################################################*/

/*---- 1. Convert VALUE (text) to numbers ------------------------------*/
data _long;
  set esg.esg_banks (keep = orgpermid year fieldid fieldname value valuescore);
  length v $60;
  v = upcase(strip(value));

  /* letter grades (D- to A+) */
  select (v);
    when ('D-') g = 1;   when ('D')  g = 2;   when ('D+') g = 3;
    when ('C-') g = 4;   when ('C')  g = 5;   when ('C+') g = 6;
    when ('B-') g = 7;   when ('B')  g = 8;   when ('B+') g = 9;
    when ('A-') g = 10;  when ('A')  g = 11;  when ('A+') g = 12;
    otherwise g = .;
  end;

  if not missing(g) then do;
    if not missing(valuescore) then do;             /* numeric score if given */
      val = valuescore;
      if 0 <= val <= 1 then val = val * 100;
    end;
    else val = (g - 0.5) / 12 * 100;                /* grade midpoint, 0-100 */
  end;
  else if v in ('TRUE', 'YES', 'Y')  then val = 1;
  else if v in ('FALSE', 'NO', 'N')  then val = 0;
  else val = input(v, ?? best32.);                  /* numbers; dates -> missing */

  if val in (-9999, -99999) then val = .;

  /* 1 = score taken from the letter-grade midpoint (no numeric score) */
  from_grade = (not missing(g) and missing(valuescore));
  keep orgpermid year fieldid fieldname val from_grade;
run;

proc sort data = _long nodupkey;
  by orgpermid year fieldid;
run;

/*---- 2. Long -> wide: one row per company-year --------------------------*/
proc transpose data = _long out = _wide (drop = _name_ _label_) prefix = f;
  by orgpermid year;
  id fieldid;
  idlabel fieldname;
  var val;
run;

/*---- 3. Add identifiers (CUSIP, ISIN, ticker, name, SIC) ----------------*/
proc sql;
  create table _ids as
  select orgpermid, year,
         max(cusip)   as cusip,
         max(isin)    as isin,
         max(ticker)  as ticker,
         max(comname) as comname,
         max(siccode) as siccode
  from esg.esg_banks
  group by orgpermid, year;
quit;

/*---- 3a. Letter-grade check: where do the scores come from? ------------
   Items 1-6 are the ESG, ESG combined, controversies and E, S, G
   pillar scores. score_from_grade = 1 if any of them for the
   bank-year is a letter-grade midpoint rather than a numeric score. */
proc sql;
  create table _gradeflag as
  select orgpermid, year, max(from_grade) as score_from_grade
  from _long
  where fieldid in (1, 2, 3, 4, 5, 6)
  group by orgpermid, year;

  create table esg.esg_grade_check as
  select fieldid,
         max(fieldname)                          as fieldname,
         count(*)                                as n_rows,
         sum(from_grade = 0 and not missing(val)) as n_numeric_score,
         sum(from_grade)                         as n_grade_midpoint,
         calculated n_grade_midpoint / calculated n_rows as share_midpoint format = percent8.1
  from _long
  where fieldid in (1, 2, 3, 4, 5, 6)
  group by fieldid
  order by fieldid;

  title "Source of ESG scores: numeric VALUESCORE vs letter-grade midpoint";
  select * from esg.esg_grade_check;
  title;
quit;

data esg.esg_banks_wide;
  merge _ids _wide _gradeflag;
  by orgpermid year;
  label score_from_grade = "ESG scores taken from letter-grade midpoints";
  length cusip8 $8;
  cusip8 = substr(strip(cusip), 1, 8);
run;

/*---- 4. Item dictionary: what each column means ------------------------*/
proc sql;
  create table esg.esg_item_list as
  select fieldid,
         cats('f', fieldid)          as column_name length = 10,
         max(fieldname)              as fieldname,
         max(pillar)                 as pillar,
         max(hierarchy)              as hierarchy,
         count(*)                    as n_rows,
         count(distinct orgpermid)   as n_banks
  from esg.esg_banks
  group by fieldid
  order by fieldid;
quit;

/*---- 5. Checks -----------------------------------------------------------*/
proc sql;
  title "Wide ESG file: one row per bank-year";
  select count(*) as bank_years,
         count(distinct orgpermid) as banks,
         min(year) as first_year, max(year) as last_year
  from esg.esg_banks_wide;
  title;
quit;

proc print data = esg.esg_banks_wide (obs = 5) label;
  var orgpermid year comname cusip8 f1 f3 f4 f5 f6 f206 f263 f246 f253;
  title "First rows of the wide ESG file (column labels = item names)";
run;
title;

proc print data = esg.esg_item_list (obs = 40);
  title "Item dictionary (first 40 items)";
run;
title;

proc datasets lib = work nolist;
  delete _long _wide _ids _gradeflag;
quit;


/*####################################################################
  SECTION 4.  MERGE AND ESTIMATION SAMPLES
####################################################################*/

/*==================================================================
  04_merge_samples.sas  -  Merge Compustat, CRSP risk and ESG;
                           build the estimation samples

  Input : comp.bank_panel, root.downside_risk_all, esg.esg_banks_wide
  Output: root.bank_final_panel   one row per gvkey-fyear
          root.link_gvkey_permno  Compustat-CRSP link
          root.bank_analysis      fiscal years &sample_first+, analysis variables
          root.bank_m1            full sample (fundamentals model)
          root.bank_esg           ESG sample (complete data)
          bank_m1.csv, bank_esg.csv, bank_analysis.csv in &out_dir

  Timing: fundamentals, ESG and market risk controls in fiscal year t;
          downside risk (targets) in calendar year t+1.
  Link  : CRSP-Compustat merged link table if available (LU/LC, P/C,
          valid at the fiscal year-end), otherwise 8-digit CUSIP.

  Main samples exclude short-window rows (short_window_1y = 1);
  they are kept in the files so that robustness tests can add them.
==================================================================*/

/*##################################################################
  PART 1. Merge all data
##################################################################*/

%macro merge_all(
    panel = comp.bank_panel,            /* Compustat bank panel            */
    risk  = root.downside_risk_all,     /* CRSP downside risk              */
    esgw  = esg.esg_banks_wide,         /* ESG, one row per company-year   */
    crsp  = root.stock_banks_1985,      /* CRSP daily file (for CUSIP)     */
    ccm   = root.ccmxpf_lnkhist,        /* CCM link table, if available    */
    out   = root.bank_final_panel
);

  %local useccm;
  %let useccm = %sysfunc(exist(&ccm));

  /*---- 1. Link Compustat gvkey to CRSP permno -----------------------*/
  %if &useccm = 1 %then %do;
    %put NOTE: Linking Compustat and CRSP with the CCM link table;
    proc sql;
      create table _link as
      select a.gvkey, a.fyear, b.lpermno as permno
      from &panel (keep = gvkey fyear datadate) as a
           inner join &ccm as b
           on  a.gvkey = b.gvkey
           and b.linktype in ('LU', 'LC')
           and b.linkprim in ('P', 'C')
           and b.linkdt <= a.datadate
           and (a.datadate <= b.linkenddt or missing(b.linkenddt));
    quit;
  %end;
  %else %do;
    %put NOTE: No CCM link table - linking Compustat and CRSP on 8-digit CUSIP;
    proc sql;
      create table _crspcus as
      select permno, substr(hdrcusip, 1, 8) as cusip8 length = 8,
             count(*) as ndays
      from &crsp (keep = permno hdrcusip)
      group by permno, calculated cusip8;

      create table _crspcus2 as
      select * from _crspcus
      group by cusip8
      having ndays = max(ndays);

      create table _link as
      select a.gvkey, a.fyear, b.permno
      from &panel (keep = gvkey fyear cusip) as a
           inner join _crspcus2 as b
           on substr(a.cusip, 1, 8) = b.cusip8;
    quit;
  %end;

  proc sort data = _link nodupkey;
    by gvkey fyear;
  run;

  data root.link_gvkey_permno;          /* saved for the crisis-return program */
    set _link;
  run;

  /*---- 2. Base panel with permno, CUSIP-8 and risk year -------------*/
  proc sort data = &panel out = _base;
    by gvkey fyear;
  run;

  data _base;
    merge _base (in = a) _link;
    by gvkey fyear;
    if a;
    length cusip8 $8;
    cusip8    = substr(strip(cusip), 1, 8);
    risk_year = fyear + 1;
  run;

  /*---- 3. Downside risk in t+1 (targets) -----------------------------
     log_mcap and siccd are dropped here: they are t+1 information     */
  proc sort data = _base;
    by permno risk_year;
  run;

  proc sort data = &risk (drop = log_mcap siccd) out = _risk1;
    by permno year;
  run;

  data _base;
    merge _base (in = a)
          _risk1 (rename = (year = risk_year) in = r);
    by permno risk_year;
    if a;
    has_risk = r;
  run;

  /*---- 4. Selected risk in t (controls / lagged risk) ----------------*/
  data _risk0;
    set &risk (keep = permno year es5_loss_1y semidev_ann_1y beta_1y
                      beta_down_1y idio_vol_ann_1y ncskew log_mcap);
    rename year            = fyear
           es5_loss_1y     = es5_loss_1y_t
           semidev_ann_1y  = semidev_ann_1y_t
           beta_1y         = beta_1y_t
           beta_down_1y    = beta_down_1y_t
           idio_vol_ann_1y = idio_vol_ann_1y_t
           ncskew          = ncskew_t
           log_mcap        = log_mcap_t;
  run;

  proc sort data = _risk0;
    by permno fyear;
  run;

  proc sort data = _base;
    by permno fyear;
  run;

  data _base;
    merge _base (in = a) _risk0;
    by permno fyear;
    if a;
  run;

  /*---- 5. ESG in year t (on CUSIP-8 and fiscal year) -----------------*/
  proc sort data = &esgw
            out = _esg (rename = (year = fyear cusip = esg_cusip isin = esg_isin
                                  ticker = esg_ticker comname = esg_comname
                                  siccode = esg_sic))
            nodupkey;
    by cusip8 year;
  run;

  proc sort data = _base;
    by cusip8 fyear;
  run;

  data &out;
    merge _base (in = a) _esg (in = e);
    by cusip8 fyear;
    if a;
    has_esg = (e and not missing(cusip8));
  run;

  proc sort data = &out;
    by gvkey fyear;
  run;

  /*---- 6. Checks --------------------------------------------------------*/
  proc sql;
    title "Final panel: Compustat (t) + ESG (t) + downside risk (t+1)";
    select count(*)                     as bank_years format = comma10.,
           count(distinct gvkey)        as banks,
           sum(not missing(permno))     as linked_crsp format = comma10.,
           sum(has_risk)                as with_risk_t1 format = comma10.,
           sum(has_esg)                 as with_esg format = comma10.,
           sum(has_esg and has_risk)    as esg_and_risk format = comma10.,
           count(distinct case when has_esg and has_risk then gvkey end)
                                        as banks_esg_risk
    from &out;
    title;
  quit;

  proc freq data = &out;
    tables fyear * has_esg / norow nocol nopercent;
    where has_risk = 1;
    title "Bank-years with risk (t+1), by year and ESG coverage";
  run;
  title;

  /*---- 7. Export for Python / Stata -------------------------------------*/
  proc export data = &out
              outfile = "&root\bank_final_panel.csv"
              dbms = csv replace;
  run;

  proc datasets lib = work nolist;
    delete _link _base _risk1 _risk0 _esg _crspcus _crspcus2;
  quit;

%mend merge_all;

%merge_all;

/*##################################################################
  PART 2. Analysis file: fiscal years &sample_first onward
##################################################################*/

/*---- 1. Compustat CAMELS ratios: every winsorized (_w) variable ----*/
proc sql noprint;
  select name into :camels separated by ' '
  from dictionary.columns
  where libname = 'COMP' and memname = 'BANK_PANEL'
    and upcase(name) like '%^_W' escape '^';
quit;
%put NOTE: Compustat ratios kept: &camels;

/*---- 1b. Stakeholder, reporting and carbon items for the mechanism tests
           Looked up by Refinitiv field name in esg.esg_item_list, so the
           code does not depend on field numbers. An item that is not in
           the bank ESG file is created as missing.                      ----*/
data _want;
  length newname $32 fieldname $80;
  input newname $ fieldname $;
  datalines;
cat_community     ESGCommunityScore
cat_product       ESGProductResponsibilityScore
cat_workforce     ESGWorkforceScore
cat_humanrights   ESGHumanRightsScore
cat_emissions     ESGEmissionsScore
cat_resource      ESGResourceUseScore
cat_innovation    ESGInnovationScore
csr_report        CsrSustainabilityReporting
csr_audit         CsrSustainabilityExternalAudit
gri               GriReportGuidelines
csr_committee     CsrSustainabilityCommittee
comm_lending      CommunityLendingAndInvestments
donations_rev     TotalDonationsToRevenues
ethics_controv    BusinessEthicsControversies
consumer_controv  ConsumerComplaintsControversies
equator           EquatorPrinciplesOrEnvironmentalProjectFinancing
golden_parachute  GoldenParachute
poison_pill       PoisonPill
antitakeover      AntiTakeoverDevicesAboveTwo
crisis_mgmt       CrisisManagementSystems
whistleblower     WhistleblowerProtection
co2_rev           TotalCO2EquivalentsEmissionsToRevenues
co2_est           AnalyticEstimatesCO2EquivalentsEmissionTotal
;
run;

%let xassign = ;
%let xvars   = ;
proc sql noprint;
  create table _map as
  select w.newname, w.fieldname, i.fieldid, i.n_banks, i.n_rows
  from _want as w left join esg.esg_item_list as i
  on upcase(strip(w.fieldname)) = upcase(strip(i.fieldname))
  order by w.newname;

  select catx(' ', newname, '=', cats('f', fieldid, ';'))
         into :xassign separated by ' '
  from _map where not missing(fieldid);

  select newname into :xvars separated by ' ' from _map;
quit;

proc print data = _map noobs;
  title "Mechanism items: Refinitiv field, field number and bank coverage";
run;
title;
%put NOTE: Mechanism items requested: &xvars;

/*---- 2. Build the analysis file ------------------------------------*/
data root.bank_analysis;
  set root.bank_final_panel;
  length &xvars 8;
  where fyear >= &sample_first and has_risk = 1;

  /* Crisis indicator for the target year (t+1) */
  risk_year = fyear + 1;
  crisis    = (risk_year in (&crisis_list));

  /* ESG scores (year t) */
  esg          = f1;
  esgc         = f2;
  controv      = f3;
  controv_rev  = 100 - f3;
  env          = f4;
  gov          = f5;
  soc          = f6;
  mgmt         = f14;
  shrhold      = f15;
  csrstrat     = f16;

  /* Board and pay items (year t) */
  board_size   = f206;
  board_indep  = f263;
  board_female = f246;
  board_skills = f251;
  board_tenure = f241;
  ceo_duality  = f253;   /* Refinitiv: CEO chairs the board or chair is a former CEO */
  board_attend = f202;
  staggered    = f407;
  pay_longterm = f257;
  pay_esg      = f269;
  pay_controv  = f233;

  /* Stakeholder, reporting and carbon items (year t) */
  &xassign

  label esg          = "ESG score (t)"
        esgc         = "ESG combined score (t)"
        controv_rev  = "100 - controversies score (t)"
        env          = "Environmental pillar (t)"
        soc          = "Social pillar (t)"
        gov          = "Governance pillar (t)"
        mgmt         = "Management score (t)"
        shrhold      = "Shareholders score (t)"
        csrstrat     = "CSR strategy score (t)"
        board_size   = "Board size (t)"
        board_indep  = "Independent board members % (t)"
        board_female = "Female directors % (t)"
        board_skills = "Board specific skills % (t)"
        board_tenure = "Average board tenure (t)"
        ceo_duality  = "CEO duality (t)"
        board_attend = "Board meeting attendance (t)"
        staggered    = "Staggered board (t)"
        pay_longterm = "Exec pay linked to long-term objectives (t)"
        pay_esg      = "Sustainability pay incentives (t)"
        pay_controv  = "Management pay controversies (t)"
        crisis       = "Target year is 2008, 2009, 2020 or 2023";

  keep
    /* identifiers and flags */
    gvkey permno cusip8 fyear risk_year has_esg crisis
    short_window_1y last_trade_year distress_exit score_from_grade
    /* Compustat fundamentals (t) */
    &camels
    /* market controls (t) */
    log_mcap_t beta_1y_t beta_down_1y_t es5_loss_1y_t
    semidev_ann_1y_t idio_vol_ann_1y_t ncskew_t
    /* ESG (t) */
    esg esgc controv controv_rev env soc gov mgmt shrhold csrstrat
    board_size board_indep board_female board_skills board_tenure
    ceo_duality board_attend staggered pay_longterm pay_esg pay_controv
    &xvars
    /* targets (t+1) */
    es5_loss_1y var5_loss_1y semidev_ann_1y beta_down_1y rel_beta_down_1y
    ncskew duvol crash
    es5_loss_3y semidev_ann_3y;              /* robustness */
run;

proc sort data = root.bank_analysis;
  by gvkey fyear;
run;

/*---- 3. Checks -----------------------------------------------------*/
proc sql;
  title "Analysis file, &sample_first onward";
  select count(*)                                   as bank_years format = comma10.,
         count(distinct gvkey)                      as banks,
         sum(has_esg)                               as esg_years  format = comma10.,
         count(distinct case when has_esg then gvkey end) as esg_banks,
         min(fyear) as first_year, max(fyear) as last_year
  from root.bank_analysis;
  title;
quit;

proc freq data = root.bank_analysis;
  tables fyear * has_esg / norow nocol nopercent;
  title "Bank-years by year and ESG coverage";
run;
title;

proc means data = root.bank_analysis n mean std p1 p50 p99 maxdec = 3;
  var es5_loss_1y semidev_ann_1y beta_down_1y ncskew crash
      esg env soc gov controv_rev board_indep board_female board_size;
  title "Key variables";
run;
title;

proc contents data = root.bank_analysis varnum short;
run;

/*---- 4. Export for Python / Stata ----------------------------------*/
proc export data = root.bank_analysis
            outfile = "&out_dir\bank_analysis.csv"
            dbms = csv replace;
run;

/*##################################################################
  PART 3. Estimation samples
##################################################################*/

%let maxmiss = 0.10;

/* Always kept, never dropped */
%let protect = gvkey permno cusip8 fyear risk_year has_esg crisis
               es5_loss_1y semidev_ann_1y beta_down_1y ncskew duvol crash
               esg env soc gov controv_rev;

/* Kept if present, but not required for a complete row */
%let optional = es5_loss_3y semidev_ann_3y var5_loss_1y rel_beta_down_1y
                short_window_1y last_trade_year distress_exit score_from_grade
                &xvars;

/* Not available in the last trading year of a bank (short window):
   weekly crash measures need 26 weeks, betas need enough market days */
%let not_short = ncskew duvol crash beta_down_1y;

ods excel file = "&res_dir\final_samples.xlsx"
          options (sheet_interval = "proc" embedded_titles = "yes");

/*---- 1. Share missing per variable (scored ESG sample) -------------*/
proc means data = root.bank_analysis (drop = pay_controv) noprint;
  where not missing(esg) and short_window_1y = 0;   /* as in the main sample */
  var _numeric_;
  output out = _nm (drop = _type_ _freq_) nmiss = ;
run;

proc sql noprint;
  select count(*) into :nesg trimmed
  from root.bank_analysis where not missing(esg) and short_window_1y = 0;
quit;

proc transpose data = _nm out = _nm2 (rename = (_name_ = varname col1 = nmiss));
run;

data _nm2;
  set _nm2;
  pct_miss = nmiss / &nesg;
  protected = (findw(upcase("&protect &optional"), upcase(strip(varname)), ' ') > 0);
  drop_it   = (pct_miss > &maxmiss and protected = 0);
  format pct_miss percent8.1;
run;

proc sort data = _nm2;
  by descending pct_miss;
run;

proc print data = _nm2 noobs;
  title "Missing share by variable (drop_it = 1 means removed)";
run;
title;

proc sql noprint;
  select varname into :dropvars separated by ' '
  from _nm2 where drop_it = 1;

  select varname into :required separated by ' '
  from _nm2
  where drop_it = 0
    and findw(upcase("&optional"), upcase(strip(varname)), ' ') = 0;
quit;
%put NOTE: Dropped: pay_controv &dropvars;
%put NOTE: Required for complete row: &required;

/* requirement for short-window rows: the same list without &not_short */
%let required_short = ;
%macro _short_list;
  %local i v;
  %do i = 1 %to %sysfunc(countw(&required));
    %let v = %scan(&required, &i);
    %if %sysfunc(indexw(%upcase(&not_short), %upcase(&v))) = 0 %then
      %let required_short = &required_short &v;
  %end;
%mend _short_list;
%_short_list;

/*---- 2. ESG sample: complete on required variables -----------------*/
data root.bank_esg;
  set root.bank_analysis (drop = pay_controv &dropvars);
  where not missing(esg);
  if short_window_1y = 1 then ok = (cmiss(of &required_short) = 0);
  else                        ok = (cmiss(of &required) = 0);
  if ok and not missing(cusip8);
  drop ok;
run;

/*---- 3. M1 sample: all bank-years, fundamentals + targets ----------*/
proc sql noprint;
  select name into :m1vars separated by ' '
  from dictionary.columns
  where libname = 'ROOT' and memname = 'BANK_ESG'
    and (upcase(name) like '%^_W' escape '^' or upcase(name) like '%^_T' escape '^')
    and findw(upcase("&dropvars"), upcase(name), ' ') = 0;
quit;

data root.bank_m1;
  set root.bank_analysis (drop = pay_controv &dropvars);
  if short_window_1y = 1 then ok = (cmiss(of &m1vars es5_loss_1y semidev_ann_1y) = 0);
  else ok = (cmiss(of &m1vars es5_loss_1y semidev_ann_1y beta_down_1y ncskew duvol crash) = 0);
  if ok;
  drop ok;
run;

/*---- 4. Counts -----------------------------------------------------*/
proc sql;
  title "Final samples";
  select 'M1: fundamentals' as sample length = 20,
         count(*) as bank_years format = comma10.,
         count(distinct gvkey) as banks,
         min(fyear) as first_year, max(fyear) as last_year
  from root.bank_m1
  union all
  select 'M2/M3: ESG',
         count(*), count(distinct gvkey), min(fyear), max(fyear)
  from root.bank_esg;
  title;
quit;

proc freq data = root.bank_esg;
  tables fyear / nocum;
  title "ESG sample by fiscal year";
run;
title;

proc means data = root.bank_esg n mean std p1 p50 p99 maxdec = 3;
  var _numeric_;
  title "Descriptive statistics, ESG sample";
run;
title;

ods excel close;

proc means data = root.bank_esg n nmiss mean std min max maxdec = 3;
  var &xvars;
  title "Mechanism items in the ESG sample (coverage)";
run;
title;

/*---- 5. Export -----------------------------------------------------*/
proc export data = root.bank_m1
            outfile = "&out_dir\bank_m1.csv" dbms = csv replace;
run;

proc export data = root.bank_esg
            outfile = "&out_dir\bank_esg.csv" dbms = csv replace;
run;

proc datasets lib = work nolist;
  delete _nm _nm2;
quit;

/*##################################################################
  PART 4. Table 1: sample construction
##################################################################*/

proc sql;
  title "Table 1: Sample construction";

  select '1. CRSP downside risk measures (bank-years)' as step length = 64,
         count(*) as bank_years format = comma12.,
         count(distinct permno) as banks
  from root.downside_risk_all
  where short_window_1y = 0

  union all
  select '2. Compustat banks, fiscal years &comp_first-2024',
         count(*), count(distinct gvkey)
  from comp.bank_panel
  where &comp_first <= fyear <= 2024

  union all
  select '3. Linked to CRSP, risk in t+1, fiscal years &sample_first-2023',
         count(*), count(distinct gvkey)
  from root.bank_final_panel
  where &sample_first <= fyear <= 2023 and has_risk = 1 and short_window_1y = 0

  union all
  select '4. Full sample (bank_m1, complete data)',
         sum(short_window_1y = 0), count(distinct case when short_window_1y = 0 then gvkey end)
  from root.bank_m1

  union all
  select '5. With any Refinitiv ESG data',
         sum(short_window_1y = 0), count(distinct case when short_window_1y = 0 then gvkey end)
  from root.bank_analysis
  where has_esg = 1

  union all
  select '6. With an ESG score',
         sum(short_window_1y = 0), count(distinct case when short_window_1y = 0 then gvkey end)
  from root.bank_analysis
  where not missing(esg)

  union all
  select '7. ESG sample (bank_esg, complete data)',
         sum(short_window_1y = 0), count(distinct case when short_window_1y = 0 then gvkey end)
  from root.bank_esg

  union all
  select '8. Added: last trading year of a bank, full sample',
         sum(short_window_1y = 1), count(distinct case when short_window_1y = 1 then gvkey end)
  from root.bank_m1

  union all
  select '9. Added: last trading year of a bank, ESG sample',
         sum(short_window_1y = 1), count(distinct case when short_window_1y = 1 then gvkey end)
  from root.bank_esg;

  title "Banks in their last trading year, ESG sample (failed or acquired)";
  select gvkey, fyear, risk_year, es5_loss_1y format = 8.4, distress_exit
  from root.bank_esg
  where short_window_1y = 1
  order by risk_year, gvkey;
  title;
quit;


/*####################################################################
  SECTION 5.  CRISIS-WINDOW RETURNS
####################################################################*/

/*==================================================================
  05_crisis_returns.sas  -  Bank stock returns during crisis windows

  Input : root.stock_banks_1985, root.mktinfo_1985   (CRSP CIZ daily)
          root.link_gvkey_permno, root.bank_analysis (from 04)
  Output: root.crisis_returns     one row per bank and crisis window
          crisis_returns.csv in &out_dir

  Windows (set in 00_config.sas):
    GFC   &ev1
    COVID &ev2
    SVB   &ev3
  Each line gives the window name, first and last day, and the fiscal
  year whose ESG scores and bank characteristics are used (the last
  fiscal year that ends before the window).

  For every bank that trades on the first days of a window:
    bhr       buy-and-hold return over the window (raw)
    bhar      bhr minus the buy-and-hold CRSP value-weighted return over
              the same trading days (market-adjusted)
    mdd       maximum drawdown within the window
    exited    1 if the bank stops trading before the window ends
              (CRSP CIZ returns include the delisting return)
==================================================================*/

%macro crisis_returns;

  %local e name d1 d2 fy;

  /* common shares, same filters as the risk measures */
  data _cd;
    set root.stock_banks_1985 (keep = permno dlycaldt dlyret sharetype securitytype
                                      securitysubtype usincflg issuertype primaryexch);
    if sharetype = 'NS' and securitytype = 'EQTY' and securitysubtype = 'COM'
       and usincflg = 'Y' and issuertype in ('ACOR', 'CORP')
       and primaryexch in ('N', 'A', 'Q');
    if not missing(dlyret) and dlyret > -1;
    keep permno dlycaldt dlyret;
  run;

  proc datasets lib = work nolist;
    delete _crisis;
  quit;

  %do e = 1 %to 3;
    %let name = %scan(&&ev&e, 1, %str( ));
    %let d1   = %scan(&&ev&e, 2, %str( ));
    %let d2   = %scan(&&ev&e, 3, %str( ));
    %let fy   = %scan(&&ev&e, 4, %str( ));

    /* last market trading day in the window */
    proc sql noprint;
      select max(dlycaldt) into :mlast trimmed
      from root.mktinfo_1985
      where "&d1"d <= dlycaldt <= "&d2"d;

      create table _w as
      select a.permno, a.dlycaldt as date, a.dlyret as ret, b.vwretd as mret
      from _cd as a inner join root.mktinfo_1985 as b
      on a.dlycaldt = b.dlycaldt
      where "&d1"d <= a.dlycaldt <= "&d2"d
      order by permno, date;
    quit;

    data _r;
      set _w;
      by permno;
      retain idx midx peak mdd n first_day;
      if first.permno then do;
        idx = 1; midx = 1; peak = 1; mdd = 0; n = 0; first_day = date;
      end;
      idx  = idx  * (1 + ret);
      midx = midx * (1 + mret);
      peak = max(peak, idx);
      mdd  = min(mdd, idx / peak - 1);
      n    = n + 1;
      if last.permno then do;
        length event $5;
        event    = "&name";
        fyear    = &fy;
        bhr      = idx - 1;
        mkt_bhr  = midx - 1;
        bhar     = bhr - mkt_bhr;
        mdd_loss = -mdd;
        n_days   = n;
        last_day = date;
        exited   = (date < &mlast);
        /* the bank must trade in the first week of the window */
        if first_day <= "&d1"d + 7 then output;
      end;
      format first_day last_day yymmdd10.;
      keep permno event fyear bhr mkt_bhr bhar mdd_loss n_days first_day last_day exited;
    run;

    proc append base = _crisis data = _r force;
    run;
  %end;

  /* link to Compustat (gvkey) and add ESG and characteristics of fiscal year t */
  proc sql;
    create table root.crisis_returns (drop = gvkey_a fyear_a) as
    select c.event, c.permno, l.gvkey, c.fyear, c.bhr, c.mkt_bhr, c.bhar,
           c.mdd_loss, c.n_days, c.first_day, c.last_day, c.exited,
           a.*
    from _crisis as c
         inner join root.link_gvkey_permno as l
           on c.permno = l.permno and c.fyear = l.fyear
         left join root.bank_analysis (rename = (gvkey = gvkey_a fyear = fyear_a)
                                       drop = permno risk_year
                                       short_window_1y last_trade_year distress_exit
                                       es5_loss_1y var5_loss_1y semidev_ann_1y
                                       beta_down_1y rel_beta_down_1y ncskew duvol crash
                                       es5_loss_3y semidev_ann_3y) as a
           on l.gvkey = a.gvkey_a and c.fyear = a.fyear_a
    order by event, gvkey;

    title "Crisis windows: banks and ESG coverage";
    select event,
           count(*)                       as banks,
           sum(not missing(esg))          as with_esg,
           sum(exited)                    as stopped_trading,
           mean(bhr)  format = 8.4        as mean_bhr,
           mean(bhar) format = 8.4        as mean_bhar
    from root.crisis_returns
    group by event;
    title;
  quit;

  /* quick check: crisis return on the ESG score, robust standard errors */
  proc sort data = root.crisis_returns out = _chk;
    by event;
  run;

  proc stdize data = _chk out = _chk method = std;
    by event;
    var esg env soc gov;
  run;

  proc reg data = _chk plots = none;
    by event;
    model bhr = esg log_mcap_t eq_ta_w roa_w npl_w wholesale_w ltd_w
                beta_1y_t es5_loss_1y_t / hcc;
  run;
  quit;

  proc export data = root.crisis_returns
              outfile = "&out_dir\crisis_returns.csv"
              dbms = csv replace;
  run;

  proc datasets lib = work nolist;
    delete _cd _w _r _crisis _chk;
  quit;

%mend crisis_returns;

%crisis_returns;


%put NOTE: All SAS sections finished. Next step: run python run_all.py in folder "python".;
