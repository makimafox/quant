"""Time Series only. UNVERIFIED provenance. Read inputs; write only EDA/Time_Series/."""
from pathlib import Path
import os,json,hashlib,html,warnings,platform
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.mplconfig'))
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels
from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf
from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
from statsmodels.stats.multitest import multipletests

FLAG='UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close'
MAPPING='Derived analytical convention: source label date + 1 calendar day at 17:00 America/New_York; not verified historical close/availability'
FIGURES=[]

def protected_hashes():
    paths=list((ROOT/'src/quant/data').rglob('*.csv'))+list((ROOT/'src/quant/data').rglob('*.py'))
    paths+=list((ROOT/'EDA').rglob('*'))
    paths += [ROOT/'eda_codex.ipynb',ROOT/'src/quant/eda/eda.ipynb',ROOT/'docker-compose.yml',ROOT/'pyproject.toml',ROOT/'uv.lock']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            if p.is_file() and HERE not in p.parents and '__pycache__' not in p.parts}

def save(df,name):
    df=df.copy();df['provenance_status']=FLAG;df.to_csv(HERE/name,index=False)

def plot(name,title):
    fig=plt.gcf();fig.suptitle(title,fontsize=13)
    fig.text(.01,.005,FLAG+' | Native consecutive observations; derived close mapping',fontsize=7)
    fig.tight_layout(rect=(0,.035,1,.94));p=HERE/'figures'/name
    fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig);FIGURES.append(name)

def load_sessions():
    data=ROOT/'src/quant/data'
    native=pd.read_csv(data/'cleaned/cleaned_market_prices.csv',float_precision='round_trip')
    g=native.loc[native.symbol.eq('XAUUSD')].sort_values('trade_date').reset_index(drop=True)
    raw=pd.read_csv(data/'raw/XAUUSD_raw.csv',float_precision='round_trip')
    g=g.merge(raw[['date','timestamp_utc','close']].rename(columns={'date':'trade_date','close':'raw_close'}),on='trade_date',how='left',validate='one_to_one')
    assert len(g)==2581 and g.trade_date.is_unique
    assert np.allclose(g.close,g.raw_close,rtol=0,atol=1e-10)
    assert g.close.gt(0).all() and np.isfinite(g.close).all()
    labels=pd.to_datetime(g.trade_date)
    # Calendar addition occurs BEFORE localization: handles 23/25-hour DST intervals.
    local_close=(labels+pd.Timedelta(days=1)+pd.Timedelta(hours=17)).dt.tz_localize('America/New_York')
    g['source_label_date']=g.trade_date
    g['source_open_label_utc']=pd.to_datetime(g.timestamp_utc,utc=True)
    g['source_open_label_new_york']=g.source_open_label_utc.dt.tz_convert('America/New_York')
    g['derived_session_close_new_york']=local_close
    g['derived_session_close_utc']=local_close.dt.tz_convert('UTC')
    g['derived_session_close_bangkok']=local_close.dt.tz_convert('Asia/Bangkok')
    g['session_close_mapping_status']=MAPPING
    g['source_open_label_exception']=g.source_open_label_new_york.dt.hour.ne(17)
    g['elapsed_label_calendar_days']=labels.diff().dt.days
    g['elapsed_derived_close_hours']=g.derived_session_close_utc.diff().dt.total_seconds()/3600
    g['elapsed_source_open_label_hours']=g.source_open_label_utc.diff().dt.total_seconds()/3600
    g['label_to_derived_close_hours']=(g.derived_session_close_utc-g.source_open_label_utc).dt.total_seconds()/3600
    g['previous_source_label']=g.source_label_date.shift()
    g['previous_derived_close_utc']=g.derived_session_close_utc.shift()
    g['price_change']=g.close.diff()
    g['simple_return']=g.close/g.close.shift()-1
    g['log_price']=np.log(g.close)
    g['log_return']=np.log(g.close/g.close.shift())
    g['abs_log_return']=g.log_return.abs()
    # Classification uses calendar dates at derived closes. It is not a holiday certification.
    categories=[]
    for i,row in g.iterrows():
        if i==0:categories.append('initial observation; no return');continue
        days=int(row.elapsed_label_calendar_days)
        prev=g.derived_session_close_new_york.iloc[i-1].date();now=row.derived_session_close_new_york.date()
        intervening=pd.date_range(prev,now,freq='D')[1:-1]
        weekend=bool((intervening.dayofweek>=5).any())
        categories.append('one-calendar-day interval' if days==1 else
          'three-day interval spanning weekend' if days==3 and weekend else
          'extended interval with weekend; holiday/unclassified' if weekend else
          'weekday gap; holiday/unclassified')
    g['interval_group']=categories
    assert (g.elapsed_derived_close_hours.dropna()>0).all()
    assert np.allclose(np.expm1(g.log_return.iloc[1:]),g.simple_return.iloc[1:],atol=1e-14)
    for w in [20,60,252]:
        g[f'price_mean_{w}']=g.close.rolling(w,min_periods=w).mean()
        g[f'price_std_{w}']=g.close.rolling(w,min_periods=w).std(ddof=1)
        g[f'log_return_mean_{w}']=g.log_return.rolling(w,min_periods=w).mean()
        g[f'log_return_volatility_{w}']=g.log_return.rolling(w,min_periods=w).std(ddof=1)
    return g

def stationarity(g):
    rows=[]
    for name in ['close','log_price','log_return']:
        x=g[name].dropna().to_numpy();maxlag=int(12*(len(x)/100)**.25)
        for regression in (['c','ct'] if name!='log_return' else ['c']):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');a=adfuller(x,maxlag=maxlag,regression=regression,autolag='AIC')
            row=dict(series=name,test='ADF',deterministic=regression,role='primary' if regression=='c' else 'linear-trend sensitivity',
                input_n=len(x),effective_n=a[3],statistic=a[0],p_value=a[1],p_value_relation='approximate',
                selected_lag=a[2],max_candidate_lag=maxlag,lag_selection='AIC',
                critical_1pct=a[4]['1%'],critical_5pct=a[4]['5%'],critical_10pct=a[4]['10%'],
                null_hypothesis='unit root under specified deterministic terms',
                decision_5pct='reject unit-root null' if a[1]<.05 else 'do not reject unit-root null',
                warnings=' | '.join(str(w.message) for w in caught))
            rows.append(row)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');k=kpss(x,regression=regression,nlags='auto')
            msg=' | '.join(str(w.message) for w in caught)
            relation='less than reported bound' if 'smaller' in msg else 'greater than reported bound' if 'greater' in msg else 'interpolated'
            rows.append(dict(series=name,test='KPSS',deterministic=regression,role='primary' if regression=='c' else 'linear-trend sensitivity',
                input_n=len(x),effective_n=len(x),statistic=k[0],p_value=k[1],p_value_relation=relation,
                selected_lag=k[2],max_candidate_lag=np.nan,lag_selection='auto (Hobijn bandwidth)',
                critical_1pct=k[3]['1%'],critical_5pct=k[3]['5%'],critical_10pct=k[3]['10%'],
                null_hypothesis='level stationarity' if regression=='c' else 'stationarity around deterministic linear trend',
                decision_5pct='reject stationarity null' if k[1]<.05 else 'do not reject stationarity null',warnings=msg))
    return pd.DataFrame(rows)

def dependence(g):
    r=g.log_return.dropna(); lb=[];arch=[]; coeff=[]
    for name,x in [('log_return',r),('squared_log_return',r*r)]:
        t=acorr_ljungbox(x,lags=[5,10,20],model_df=0,return_df=True)
        for lag,row in t.iterrows():lb.append(dict(series=name,lag=int(lag),n=len(x),statistic=row.lb_stat,p_value=row.lb_pvalue,
          null_hypothesis='zero autocorrelation jointly through stated lag',model_df=0))
    lb=pd.DataFrame(lb);lb['p_value_holm_6_tests']=multipletests(lb.p_value,method='holm')[1]
    lb['decision_5pct_holm']=np.where(lb.p_value_holm_6_tests<.05,'reject zero-autocorrelation null','do not reject zero-autocorrelation null')
    residuals=100*(r-r.mean()) # intercept-only demeaning; no forecasting model.
    for lag in [5,10,20]:
        lm,lmp,f,fp=het_arch(residuals,nlags=lag,ddof=1)
        arch.append(dict(series='demeaned log returns in percent',n=len(r),lag=lag,ddof=1,lm_statistic=lm,p_value=lmp,
         f_statistic=f,f_p_value=fp,null_hypothesis='no ARCH effects through stated lag'))
    arch=pd.DataFrame(arch);arch['p_value_holm_3_tests']=multipletests(arch.p_value,method='holm')[1]
    arch['decision_5pct_holm']=np.where(arch.p_value_holm_3_tests<.05,'reject no-ARCH null','do not reject no-ARCH null')
    for name in ['close','log_price','log_return','squared_log_return']:
        x=r*r if name=='squared_log_return' else g[name].dropna()
        av,aci=acf(x,nlags=40,alpha=.05,fft=True,adjusted=False)
        pv,pci=pacf(x,nlags=40,method='ywmle',alpha=.05)
        for lag in range(41):coeff.append(dict(series=name,lag=lag,n=len(x),acf=av[lag],acf_ci_low=aci[lag,0],acf_ci_high=aci[lag,1],pacf=pv[lag],pacf_ci_low=pci[lag,0],pacf_ci_high=pci[lag,1],interval_note='function-generated limits not inferential for nonstationary levels' if name in ['close','log_price'] else 'nominal pointwise 95%; not multiplicity/heteroskedasticity robust'))
    return lb,arch,pd.DataFrame(coeff)

def summary(x,name):
    x=x.dropna()
    return dict(series=name,n=len(x),mean=x.mean(),median=x.median(),std=x.std(ddof=1),minimum=x.min(),q01=x.quantile(.01),q05=x.quantile(.05),q25=x.quantile(.25),q75=x.quantile(.75),q95=x.quantile(.95),q99=x.quantile(.99),maximum=x.max(),skewness=x.skew(),excess_kurtosis=x.kurt())

def gap_summaries(g):
    valid=g.loc[g.log_return.notna()]
    groups=[]
    for name,s in valid.groupby('interval_group'):
        groups.append(dict(interval_group=name,n=len(s),percent=100*len(s)/len(valid),
         min_elapsed_hours=s.elapsed_derived_close_hours.min(),max_elapsed_hours=s.elapsed_derived_close_hours.max(),
         mean_log_return_pct=100*s.log_return.mean(),median_abs_log_return_pct=100*s.abs_log_return.median(),
         mean_abs_log_return_pct=100*s.abs_log_return.mean(),std_log_return_pct=100*s.log_return.std(ddof=1),
         rms_log_return_pct=100*np.sqrt(np.mean(s.log_return**2)),p95_abs_log_return_pct=100*s.abs_log_return.quantile(.95)))
    elapsed=valid.groupby(['elapsed_label_calendar_days','elapsed_derived_close_hours']).agg(n=('log_return','size'),mean_abs_log_return=('abs_log_return','mean')).reset_index()
    return pd.DataFrame(groups),elapsed

def charts(g,coeff,gaps):
    sns.set_theme(style='whitegrid');x=g.derived_session_close_new_york.dt.tz_localize(None)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    axes[0].plot(x,g.close,lw=.8);axes[0].set_ylabel('Close (expected USD/troy oz; unverified)')
    axes[1].plot(x,g.log_price,lw=.8);axes[1].set_ylabel('ln(numerical close in source units)');axes[1].set_xlabel('Derived session-close date (New York)')
    plot('01_price_logprice.png','Gold price and log price; original native bars retained')
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
    for ax,c,label in zip(axes,['price_change','simple_return','log_return'],['Price change (source price units)','Simple return (%)','Log return (%)']):
        ax.plot(x,g[c]*(100 if 'return' in c else 1),lw=.65);ax.set_ylabel(label)
    axes[-1].set_xlabel('Derived session-close date');plot('02_changes_returns.png','Consecutive native-session changes and returns; unequal elapsed time')
    fig,axes=plt.subplots(1,3,figsize=(14,4));r=100*g.log_return.dropna()
    sns.histplot(r,bins=70,kde=True,ax=axes[0]);axes[0].set_xlabel('Native log return (%)')
    from scipy.stats import probplot
    probplot(r,dist='norm',plot=axes[1]);axes[1].set_title('Normal Q-Q (descriptive)');axes[1].set_ylabel('Log return (%)')
    sns.boxplot(x=r,ax=axes[2]);axes[2].set_xlabel('Native log return (%)');plot('03_return_distribution.png','Gold log-return distribution; extremes retained')
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    axes[0].plot(x,g.close,lw=.6,alpha=.45,label='Observed close')
    for w in [20,60,252]:
        axes[0].plot(x,g[f'price_mean_{w}'],lw=1,label=f'{w}-observation mean')
        axes[1].plot(x,g[f'price_std_{w}'],lw=1,label=f'{w}-observation SD')
    axes[0].set_ylabel('Close / trailing mean (source units)');axes[1].set_ylabel('Trailing price SD (source units)')
    for ax in axes:ax.legend(fontsize=8)
    axes[-1].set_xlabel('Derived session-close date');plot('04_rolling_price.png','Trailing price mean and sample SD; 20/60/252 native observations')
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for w in [20,60,252]:
        axes[0].plot(x,100*g[f'log_return_mean_{w}'],label=f'{w} returns',lw=1)
        axes[1].plot(x,100*g[f'log_return_volatility_{w}'],label=f'{w} returns',lw=1)
    axes[0].set_ylabel('Trailing mean log return (%)');axes[1].set_ylabel('Trailing log-return SD (%)')
    for ax in axes:ax.legend(fontsize=8)
    axes[-1].set_xlabel('Derived session-close date');plot('05_rolling_return_volatility.png','Trailing return mean and volatility; not annualized, no filled observations')
    fig,axes=plt.subplots(4,2,figsize=(13,12))
    for row,(name,s) in enumerate(coeff.groupby('series',sort=False)):
        for col,typ in enumerate(['acf','pacf']):
            ax=axes[row,col];v=s.loc[s.lag>0];ax.stem(v.lag,v[typ],markerfmt='.',basefmt=' ')
            # Zero-centered equivalents of each coefficient confidence interval.
            if name not in ['close','log_price']:
                ax.fill_between(v.lag,v[typ+'_ci_low']-v[typ],v[typ+'_ci_high']-v[typ],alpha=.18)
            ax.axhline(0,color='black',lw=.6);ax.set_title(name+' '+typ.upper());ax.set_xlabel('Lag (native observations)')
    plot('06_acf_pacf.png','Serial dependence: levels, log levels, log returns and squared log returns')
    fig,axes=plt.subplots(1,2,figsize=(13,5));v=g.loc[g.log_return.notna()].copy()
    sns.boxplot(data=v,x='elapsed_label_calendar_days',y=100*v.abs_log_return,ax=axes[0]);axes[0].set_xlabel('Calendar days between source labels');axes[0].set_ylabel('Absolute log return (%)')
    axes[1].scatter(v.elapsed_derived_close_hours,100*v.abs_log_return,s=8,alpha=.25);axes[1].set_xlabel('Hours between derived closes (UTC elapsed)');axes[1].set_ylabel('Absolute log return (%)')
    plot('07_elapsed_time_returns.png','Return magnitude versus elapsed time; association, not causal holiday effect')
    fig,ax=plt.subplots(figsize=(12,4));ax.scatter(x, g.elapsed_derived_close_hours,s=5);ax.set_ylabel('Elapsed hours between derived closes');ax.set_xlabel('Derived session-close date')
    plot('08_session_intervals.png','Close-to-close elapsed time; weekends, unresolved holiday gaps and DST')

def run():
    HERE.mkdir(exist_ok=True);(HERE/'figures').mkdir(exist_ok=True);FIGURES.clear()
    before=protected_hashes();g=load_sessions();station=stationarity(g);lb,arch,coeff=dependence(g);gaps,elapsed=gap_summaries(g)
    descriptive=pd.DataFrame([summary(g[c],c) for c in ['close','log_price','price_change','simple_return','log_return']])
    save(g,'Gold_Native_Sessions_And_Returns.csv');save(station,'Stationarity_Tests.csv');save(lb,'Ljung_Box_Tests.csv');save(arch,'ARCH_LM_Tests.csv')
    save(coeff,'ACF_PACF_Coefficients.csv');save(gaps,'Return_By_Interval_Group.csv');save(elapsed,'Elapsed_Time_Summary.csv');save(descriptive,'Return_Descriptive_Statistics.csv')
    save(g.loc[g.source_open_label_exception,['source_label_date','source_open_label_utc','source_open_label_new_york','derived_session_close_new_york','derived_session_close_utc','label_to_derived_close_hours']],'Session_Mapping_Exceptions.csv')
    save(g.loc[g.log_return.notna()].nlargest(15,'abs_log_return')[['source_label_date','derived_session_close_new_york','previous_source_label','elapsed_derived_close_hours','interval_group','close','price_change','simple_return','log_return']],'Largest_Absolute_Returns.csv')
    rolling=[]
    for w in [20,60,252]:
        v=g[f'log_return_volatility_{w}'].dropna();i=v.idxmax()
        rolling.append(dict(window_native_returns=w,n=len(v),minimum_pct=100*v.min(),median_pct=100*v.median(),maximum_pct=100*v.max(),latest_pct=100*v.iloc[-1],maximum_source_label=g.loc[i,'source_label_date'],maximum_derived_close=str(g.loc[i,'derived_session_close_new_york'])))
    rolling=pd.DataFrame(rolling);save(rolling,'Rolling_Volatility_Summary.csv');charts(g,coeff,gaps)
    assert len(g.log_return.dropna())==len(g)-1
    assert before==protected_hashes(),'Protected source or Data Quality file changed'
    result=dict(provenance_status=FLAG,stage='B only; C not executed',mapping=MAPPING,source_start=g.source_label_date.iloc[0],source_end=g.source_label_date.iloc[-1],derived_close_start=str(g.derived_session_close_new_york.iloc[0]),derived_close_end=str(g.derived_session_close_new_york.iloc[-1]),n_prices=len(g),n_returns=int(g.log_return.notna().sum()),mean_log_return=float(g.log_return.mean()),std_log_return=float(g.log_return.std()),log_return_skew=float(g.log_return.skew()),log_return_excess_kurtosis=float(g.log_return.kurt()),protected_files_unchanged=True,stationarity=station.to_dict('records'),ljung_box=lb.to_dict('records'),arch_lm=arch.to_dict('records'),gap_summary=gaps.to_dict('records'),rolling_volatility=rolling.to_dict('records'),figures=FIGURES.copy(),optional_tests='Block bootstrap, formal structural-break and calendar-effect tests not run; no seasonal or break-date claims',environment={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'statsmodels':statsmodels.__version__,'matplotlib':matplotlib.__version__})
    (HERE/'Time_Series_Results.json').write_text(json.dumps(result,indent=2,default=str),encoding='utf-8')
    (HERE/'Protected_Input_Hashes.json').write_text(json.dumps({'provenance_status':FLAG,'files':before},indent=2),encoding='utf-8')
    reports(result,station,lb,arch,gaps,descriptive,rolling)
    print(json.dumps({k:v for k,v in result.items() if k not in ['stationarity','ljung_box','arch_lm','gap_summary','rolling_volatility']},indent=2))
    return result

def reports(r,station,lb,arch,gaps,desc,rolling):
    def tab(df):return df.to_string(index=False,float_format=lambda v:f'{v:.6g}')
    primary=station.loc[station.role.eq('primary')]
    price_adf=primary.loc[primary.test.eq('ADF') & primary.series.eq('close')].iloc[0]
    ret_adf=primary.loc[primary.test.eq('ADF') & primary.series.eq('log_return')].iloc[0]
    ret_kpss=primary.loc[primary.test.eq('KPSS') & primary.series.eq('log_return')].iloc[0]
    gap_day=gaps.loc[gaps.interval_group.eq('one-calendar-day interval')].iloc[0]
    gap_weekend=gaps.loc[gaps.interval_group.eq('three-day interval spanning weekend')].iloc[0]
    lb_returns=lb.loc[lb.series.eq('log_return')]
    rejected_return_lags=', '.join(str(v) for v in lb_returns.loc[lb_returns.p_value_holm_6_tests<.05,'lag'])
    retained_return_lags=', '.join(str(v) for v in lb_returns.loc[lb_returns.p_value_holm_6_tests>=.05,'lag'])
    summary=f'''# Time Series gold time-series findings

**{FLAG}**

## Scope and mapping

{r['n_prices']:,} native bars, source labels {r['source_start']} to {r['source_end']}; {r['n_returns']:,} consecutive-observation returns. No join to the wide table. No deletion, imputation or resampling. Data Quality artifacts and protected data/code are unchanged.

User-approved analytical convention: **{MAPPING}**. Construct the next local calendar date at 17:00 first, then localize to America/New_York and convert to UTC/Bangkok. Never add a fixed 24 hours in UTC to derive the close. Original source labels remain unchanged. Derived close range: {r['derived_close_start']} to {r['derived_close_end']}.

The Thanksgiving exception (source label 2024-11-28, 18:00 New York) is retained and mapped to the following 17:00 New York by the same convention; label-to-derived-close duration is 23 hours. It is not repaired. Actual holiday early closes and publication availability are not authenticated. Mapping expresses an accepted analytical session convention, not verified source close timestamps.

## Return construction and elapsed time

Simple return = (current close / previous native close) - 1. Log return = ln(current close / previous native close). Absolute price change = current minus previous native close. The initial row has no return (no presample seed is imported). Neither returns nor gaps are split across missing calendar days. The derived table records prior labels, prior closes, label-date gaps, actual UTC elapsed hours between derived closes, and elapsed hours between stored opening labels.

{tab(gaps)}

Elapsed-time group comparisons are descriptive associations. Weekend-spanning periods include closed-market time, not equivalent hours of trading exposure. Weekday/extended gaps are holiday-or-unclassified candidates, not confirmed lost data. DST can produce 23/25-hour one-day intervals or 71/73-hour weekend intervals. Small extended-gap groups and regime composition limit inference. No duration normalization, automatic gap filling or causal holiday claim is made.

**Observed comparison:** one-day intervals (n={int(gap_day.n)}) have mean absolute log return {gap_day.mean_abs_log_return_pct:.4f}%, versus {gap_weekend.mean_abs_log_return_pct:.4f}% for weekend-spanning three-day intervals (n={int(gap_weekend.n)}). Weekend-spanning returns are not larger by this mean-magnitude measure. The 21 four-day and 7 weekday-gap intervals are too sparse and composition-dependent to establish holiday effects. All one-day intervals in this actual sample are 24 hours; DST changes occur in weekend intervals (71/72/73 hours).

## Distribution and rolling behavior

Mean native log return {100*r['mean_log_return']:.5f}%; sample SD {100*r['std_log_return']:.5f}%; skewness {r['log_return_skew']:.4f}; excess kurtosis {r['log_return_excess_kurtosis']:.4f}. See return histogram, normal Q-Q and largest-return table. Extreme observations are retained. Normal Q-Q is descriptive, not a formal normality test.

Negative skew and excess kurtosis of approximately {r['log_return_excess_kurtosis']:.2f} indicate asymmetric, heavy-tailed sample returns relative to a normal reference. This matters for uncertainty estimates: mean/SD alone underdescribe extreme outcomes. It does not authenticate extreme source prices or establish a fixed population distribution.

Trailing windows contain 20/60/252 **observations**, not calendar days. Full windows are required; no backfill. Both price mean/SD and return mean/SD are saved. Volatility is sample SD (ddof=1), expressed per native observation and not annualized; unequal elapsed times remain explicit.

{tab(rolling)}

## Stationarity evidence

ADF null: a unit root under the specified constant/trend. KPSS null: level stationarity (c), or stationarity around a deterministic linear trend (ct). Constants are primary for all three series; linear-trend versions of price/log price are specification sensitivities. ADF selects lag by AIC from the documented maximum; KPSS uses automatic bandwidth. Threshold is 5%; tests are complementary, not proof of invariance or forecastability.

{tab(station[['series','test','deterministic','statistic','p_value','p_value_relation','selected_lag','effective_n','critical_1pct','critical_5pct','critical_10pct','decision_5pct']])}

Primary price ADF: {price_adf['decision_5pct']} (p={price_adf.p_value:.6g}). Primary log-return ADF: {ret_adf['decision_5pct']} (p={ret_adf.p_value:.6g}); KPSS: {ret_kpss['decision_5pct']} (reported p={ret_kpss.p_value:.6g}; {ret_kpss.p_value_relation}). Read the log-price and trend sensitivities above before concluding. KPSS boundary p-values are bounds, not exact probabilities. Failure to reject a null does not prove it. Finite-sample results may be affected by changing variance, outliers, deterministic specification and breaks. No target is automatically differenced or finalized.

**Joint reading:** price and log-price ADF do not reject unit roots, while both level- and linear-trend KPSS reject their stationarity nulls. The evidence argues against treating either level series as stationary under these specifications. Log returns reject the ADF unit-root null and do not reject KPSS level stationarity (p > 0.10), supporting mean-stationary analysis rather than proving strict stationarity. Price ADF selects the maximum candidate lag (27), so its lag specification is a limitation, not evidence that all possible lag choices agree. Unadjusted ADF/KPSS p-values are diagnostic specification checks, not a searched collection of predictive signals.

## Serial dependence and conditional variance

ACF/PACF use native observation order through lag 40, not equal elapsed hours. PACF method is Yule–Walker MLE. Nominal pointwise 95% return-panel bands are not multiple-testing- or heteroskedasticity-robust. Independent audit correction: level-panel confidence bands are omitted because stationarity assumptions are unsupported; function-generated limits retained in CSV are not inferential for levels. Levels can show persistence due to nonstationarity; log-return dependence and squared-return dependence have different interpretations. Numeric CSV inputs use round-trip parsing.

Ljung–Box null: all autocorrelations through the stated lag are zero. Tests use raw log returns and squared raw log returns, lags 5/10/20, model_df=0. Holm adjustment covers the six reported Ljung–Box tests. Classical p-values may be affected by heteroskedasticity; rejection is not evidence of tradable mean predictability.

{tab(lb[['series','lag','statistic','p_value','p_value_holm_6_tests','decision_5pct_holm']])}

**Observed result:** return Ljung–Box rejects at lags {rejected_return_lags}, but does not reject at lag {retained_return_lags}, after the six-test Holm correction. Squared returns reject at all three reported lags. Return autocorrelations are much smaller than squared-return autocorrelations in the coefficient table/plot. Dependence in return magnitude is more pronounced than linear mean dependence; classical tests do not establish profitable predictability.

ARCH-LM null: no ARCH effects through the stated lag. Returns are multiplied by 100 and demeaned using an intercept-only mean; ddof=1 accounts for that estimated mean. No AR or forecasting model is fitted. This is a diagnostic of variance dependence; unmodeled mean dependence or variance shifts can also affect it. Holm adjustment covers three LM p-values; F results are also retained in CSV.

{tab(arch[['lag','lm_statistic','p_value','p_value_holm_3_tests','decision_5pct_holm']])}

Squared-return dependence, ARCH-LM and changing rolling volatility should be read together. Where significant, they support conditional heteroskedasticity/volatility clustering rather than constant unconditional behavior. They do not establish a unique volatility model or verify strict stationarity.

**Observed result:** all three ARCH-LM tests reject no-ARCH after Holm adjustment. Together with persistent squared-return ACF and the rolling SD chart, this supports volatility clustering. Twenty-observation volatility ranges from {rolling.iloc[0].minimum_pct:.3f}% to {rolling.iloc[0].maximum_pct:.3f}% per native return; its maximum occurs at derived close {rolling.iloc[0].maximum_derived_close}. Variance stability should not be assumed merely because log-return stationarity diagnostics support analysis of the mean. No formal structural-break date is inferred from a rolling peak.

## Limits and next step

Formal structural-break tests, block-bootstrap intervals and calendar-effect tests were not run. Rolling changes are descriptive, not estimated break dates or seasonal effects. Stationarity tests index native observations and do not make calendar-time intervals regular. No forward target, train/test split, external relationship screen or forecasting model was constructed. Original instrument provenance, quote basis, unit and historical true bar-close availability remain unverified. Review Time Series before Relationships (relationships and forecasting readiness).

## Method references

- ADF: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
- KPSS: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html
- Ljung–Box: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html
- ARCH-LM: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_arch.html
'''
    (HERE/'Time_Series_Findings.md').write_text(summary,encoding='utf-8')
    sections=['<h1>Gold time-series analysis — Time Series</h1><p><strong>'+html.escape(FLAG)+'</strong></p>',
      '<pre style="white-space:pre-wrap">'+html.escape(summary)+'</pre>']
    for title,df in [('Return descriptive statistics',desc),('Stationarity tests (full specifications and warnings)',station),('Ljung–Box',lb),('ARCH-LM',arch),('Elapsed-time comparisons',gaps),('Rolling volatility summary',rolling)]:
        sections.append('<h2>'+title+'</h2>'+df.to_html(index=False,float_format=lambda v:f'{v:.7g}'))
    for f in FIGURES:sections.append('<h2>'+html.escape(f)+'</h2><img style="max-width:100%" src="figures/'+f+'">')
    (HERE/'Gold_Time_Series_Report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Time Series | UNVERIFIED provenance</title><style>body{font-family:Arial;max-width:1250px;margin:30px auto;padding:15px}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:5px;border:1px solid #ccc}pre{font-family:inherit}</style></head><body>'+''.join(sections)+'</body></html>',encoding='utf-8')

if __name__=='__main__':run()
