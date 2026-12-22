"""Contiguous FICO segmentation using the original prefix-sum DP objective."""
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.isotonic import IsotonicRegression


def _validate(scores,defaults):
    x=np.asarray(scores,float); y=np.asarray(defaults,float)
    if x.ndim!=1 or y.shape!=x.shape or not len(x) or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
        raise ValueError("Finite scores and binary outcomes required")
    return x,y


def segment(scores,defaults,buckets=5,min_count=1):
    x,y=_validate(scores,defaults)
    if not isinstance(buckets,int) or buckets<1 or min_count<1: raise ValueError("Invalid bucket constraints")
    grouped=pd.DataFrame({"x":x,"y":y}).groupby("x").y.agg(["size","sum"])
    s=grouped.index.to_numpy(); m=len(s)
    n=np.r_[0,grouped["size"].cumsum().to_numpy()]
    k=np.r_[0,grouped["sum"].cumsum().to_numpy()]
    dp=np.full((buckets+1,m+1),-np.inf); split=np.full(dp.shape,-1,int); dp[0,0]=0
    # Precompute interval likelihoods; exactly zero for pure buckets.
    ll=np.full((m,m+1),-np.inf)
    for i in range(m):
        ns=n[i+1:]-n[i]; ks=k[i+1:]-k[i]; p=ks/ns
        ll[i,i+1:]=np.where(ns>=min_count,xlogy(ks,p)+xlogy(ns-ks,1-p),-np.inf)
    for b in range(1,buckets+1):
        for j in range(b,m+1):
            candidates=dp[b-1,:j]+ll[:j,j]
            i=int(np.argmax(candidates)); dp[b,j]=candidates[i]; split[b,j]=i
    if not np.isfinite(dp[buckets,m]): raise ValueError("No feasible segmentation")
    rows=[]; j=m
    for b in range(buckets,0,-1):
        i=split[b,j]; rows.append((s[i],s[j-1],n[j]-n[i],k[j]-k[i])); j=i
    table=pd.DataFrame(rows[::-1],columns=["observed_min","observed_max","count","defaults"])
    table["raw_pd"]=table.defaults/table["count"]
    table["smoothed_pd"]=(table.defaults+.5)/(table["count"]+1)
    # Post-processing, not a globally optimal monotonic segmentation.
    table["pd"]=IsotonicRegression(increasing=False).fit_transform(np.arange(buckets),table.smoothed_pd,sample_weight=table["count"]+1)
    return table,float(dp[buckets,m])


def predict(scores,table):
    x=np.asarray(scores,float)
    if not np.isfinite(x).all(): raise ValueError("Nonfinite score")
    lo=table.observed_min.to_numpy(); hi=table.observed_max.to_numpy()
    cuts=hi[:-1]+(lo[1:]-hi[:-1])/2
    return table.pd.to_numpy()[np.searchsorted(cuts,x,side="right")]


def demo_data(n=2400,seed=42):
    rng=np.random.default_rng(seed)
    score=rng.integers(500,851,n)
    pd_true=1/(1+np.exp((score-620)/45))
    return pd.DataFrame({"fico_score":score,"default":rng.binomial(1,pd_true)})
