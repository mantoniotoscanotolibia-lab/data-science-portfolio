"""Release-aware directional FX research with explicit delayed execution."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

FEATURES=["return_1","return_5","ma_ratio","volatility_10","rate_diff","fed_change"]

def prepare(quotes,macro):
    """Quotes: date, price (MXN per USD); macro: available_at, us_rate, mx_rate.
    Macro availability must be genuine point-in-time vintage availability.
    All dates are session dates; same-day releases excluded conservatively.
    """
    q=quotes[["date","price"]].copy()
    m=macro[["available_at","us_rate","mx_rate"]].copy()
    q["date"]=pd.to_datetime(q.date); m["available_at"]=pd.to_datetime(m.available_at)
    q=q.sort_values("date"); m=m.sort_values("available_at")
    if q.date.isna().any() or m.available_at.isna().any() or q.date.duplicated().any() or m.available_at.duplicated().any():
        raise ValueError("Dates must be unique and nonmissing")
    q["price"]=pd.to_numeric(q.price)
    if not np.isfinite(q.price).all() or (q.price<=0).any() or not np.isfinite(m[["us_rate","mx_rate"]].astype(float)).all().all():
        raise ValueError("Invalid price or rates")
    q=pd.merge_asof(q,m,left_on="date",right_on="available_at",direction="backward",allow_exact_matches=False)
    q["return_1"]=q.price.pct_change()
    q["return_5"]=q.price.pct_change(5)
    q["ma_ratio"]=q.price/q.price.rolling(5).mean()-1
    q["volatility_10"]=q.return_1.rolling(10).std()
    q["rate_diff"]=q.mx_rate-q.us_rate
    q["fed_change"]=q.us_rate.diff()
    # Observe t close, execute t+1 close, exit t+2 close. No trade at the observed price.
    q["entry_date"]=q.date.shift(-1); q["exit_date"]=q.date.shift(-2)
    q["forward_return"]=q.price.shift(-2)/q.price.shift(-1)-1
    q["target"]=np.where(q.forward_return.notna(),(q.forward_return>0).astype(int),np.nan)
    return q.dropna(subset=FEATURES+["target","exit_date"]).reset_index(drop=True)


def walk_forward(panel,min_train=120,refit=20,cost_bps=2.0):
    if min_train<10 or refit<1 or not np.isfinite(cost_bps) or not 0<=cost_bps<10000:
        raise ValueError("Invalid evaluation settings")
    if not panel.date.is_monotonic_increasing or panel.date.duplicated().any():
        raise ValueError("Panel must be chronological with unique dates")
    rows=[]; models=None; last=-refit
    for i,row in panel.iterrows():
        train=panel.loc[panel.exit_date<row.date]
        if len(train)<min_train or train.target.nunique()<2: continue
        if models is None or i-last>=refit:
            models=[make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),
                    RandomForestClassifier(n_estimators=100,max_depth=3,min_samples_leaf=10,random_state=42,n_jobs=1)]
            for model in models: model.fit(train[FEATURES],train.target)
            baseline=int(train.target.mean()>=.5)
            cutoff=train.exit_date.max(); last=i
        x=panel.loc[[i],FEATURES]
        rows.append(dict(date=row.date,entry_date=row.entry_date,exit_date=row.exit_date,
                         training_cutoff=cutoff,actual=int(row.target),baseline=baseline,
                         logistic=int(models[0].predict(x)[0]),forest=int(models[1].predict(x)[0]),
                         probability=float(models[0].predict_proba(x)[0,1]),forward_return=row.forward_return))
    out=pd.DataFrame(rows)
    if out.empty: raise ValueError("Insufficient eligible training/evaluation observations")
    # Long USD or flat; two-sided cost per separate one-session round trip.
    c=cost_bps/10000
    out["net_return"]=np.where(out.logistic==1,(1+out.forward_return)*(1-c)**2-1,0)
    out["equity"]=(1+out.net_return).cumprod()
    return out


def demo_data():
    """Seeded artificial quotes and release dates, never market observations."""
    rng=np.random.default_rng(72)
    dates=pd.bdate_range("2020-01-01",periods=450)
    r=rng.normal(0,.006,len(dates))
    quotes=pd.DataFrame({"date":dates,"price":20*np.exp(np.cumsum(r))})
    macro=pd.DataFrame({"available_at":dates[::20],"us_rate":2+np.cumsum(rng.normal(0,.1,len(dates[::20]))),
                        "mx_rate":6+np.cumsum(rng.normal(0,.1,len(dates[::20])))})
    return quotes,macro
