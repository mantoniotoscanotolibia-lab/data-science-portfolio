"""Seasonal forecast and deterministic constrained inventory optimization."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog


def forecast(prices,min_train=24):
    """Expanding window log trend/month effects vs last and seasonal-naive."""
    p=prices.copy().sort_index().astype(float)
    if not isinstance(p.index,pd.DatetimeIndex) or p.index.has_duplicates or not np.isfinite(p).all() or (p<=0).any():
        raise ValueError("Finite positive monthly prices with unique dates required")
    period=p.index.to_period("M")
    if not period.equals(pd.period_range(period[0],period[-1],freq="M")):
        raise ValueError("Consecutive monthly observations required")
    if min_train<24 or len(p)<=min_train: raise ValueError("Need 24+ training months and holdout")
    t=np.arange(len(p))/12
    month=p.index.month.to_numpy()
    X=np.column_stack([np.ones(len(p)),t,t*t]+[(month==i).astype(float) for i in range(2,13)])
    rows=[]
    for i in range(min_train,len(p)):
        beta=np.linalg.lstsq(X[:i],np.log(p.iloc[:i]),rcond=None)[0]
        rows.append((p.index[i],p.iloc[i],np.exp(X[i]@beta),p.iloc[i-1],p.iloc[i-12]))
    return pd.DataFrame(rows,columns=["date","actual","seasonal_trend","last","seasonal_naive"]).set_index("date")


def optimize_storage(prices,capacity,injection_rate,withdrawal_rate,holding_cost=0.,transaction_cost=0.,initial=0.,terminal=0.,discount_rate=0.):
    """Known forward/scenario curve, per-period rates and costs; end inventory fixed.
    Linear program assumes simultaneous injection/withdrawal allowed (no benefit
    with nonnegative costs). No claim of stochastic or tradable valuation.
    """
    p=np.asarray(prices,float)
    params=np.array([capacity,injection_rate,withdrawal_rate,holding_cost,transaction_cost,initial,terminal,discount_rate],float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or not np.isfinite(params).all() or (params<0).any() or max(initial,terminal)>capacity:
        raise ValueError("Invalid curve or constraints")
    n=len(p); disc=(1+discount_rate)**(-np.arange(n,dtype=float))
    c=np.r_[disc*(p+transaction_cost),disc*(-p+transaction_cost),disc*holding_cost]
    A=np.zeros((n+1,3*n)); b=np.zeros(n+1); b[0]=initial; b[-1]=terminal
    for i in range(n):
        A[i,i]=-1; A[i,n+i]=1; A[i,2*n+i]=1
        if i: A[i,2*n+i-1]=-1
    A[-1,-1]=1
    bounds=[(0,injection_rate)]*n+[(0,withdrawal_rate)]*n+[(0,capacity)]*n
    result=linprog(c,A_eq=A,b_eq=b,bounds=bounds,method="highs")
    if not result.success: raise ValueError(result.message)
    a,w,inv=np.split(result.x,3)
    cash=(p*(w-a)-transaction_cost*(w+a)-holding_cost*inv)*disc
    return pd.DataFrame(dict(price=p,injection=a,withdrawal=w,inventory=inv,discounted_cashflow=cash)),float(cash.sum())
