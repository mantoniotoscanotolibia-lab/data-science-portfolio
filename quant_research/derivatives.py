"""European options under GBM, no dividends, constant rates and volatility."""
import math
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def _check(S, K, T, r, sigma, kind):
    if not all(map(math.isfinite, (S, K, T, r, sigma))):
        raise ValueError("Inputs must be finite")
    if min(S, K) <= 0 or min(T, sigma) < 0 or kind not in ("call", "put"):
        raise ValueError("Invalid option parameters")


def black_scholes(S, K, T, r, sigma, kind="call"):
    """Original call formula, extended to puts and deterministic boundaries."""
    _check(S, K, T, r, sigma, kind)
    sign = 1 if kind == "call" else -1
    if T == 0 or sigma == 0:
        return max(sign * (S - K * math.exp(-r*T)), 0.)
    d1 = (math.log(S/K) + (r + sigma**2/2)*T)/(sigma*math.sqrt(T))
    d2 = d1 - sigma*math.sqrt(T)
    return sign*(S*norm.cdf(sign*d1)-K*math.exp(-r*T)*norm.cdf(sign*d2))


def greeks(S, K, T, r, sigma, kind="call"):
    """Vega/rho per unit change; theta per year of calendar time."""
    _check(S,K,T,r,sigma,kind)
    if T == 0 or sigma == 0:
        raise ValueError("Greeks require positive T and sigma")
    sign = 1 if kind == "call" else -1
    d1 = (math.log(S/K)+(r+sigma**2/2)*T)/(sigma*math.sqrt(T))
    d2 = d1-sigma*math.sqrt(T)
    return dict(delta=sign*norm.cdf(sign*d1),
                gamma=norm.pdf(d1)/(S*sigma*math.sqrt(T)),
                vega=S*norm.pdf(d1)*math.sqrt(T),
                theta=-S*norm.pdf(d1)*sigma/(2*math.sqrt(T))-sign*r*K*math.exp(-r*T)*norm.cdf(sign*d2),
                rho=sign*K*T*math.exp(-r*T)*norm.cdf(sign*d2))


def binomial(S,K,T,r,sigma,steps=500,kind="call"):
    _check(S,K,T,r,sigma,kind)
    if not isinstance(steps,int) or steps<1:
        raise ValueError("steps must be a positive integer")
    if T==0 or sigma==0:
        return black_scholes(S,K,T,r,sigma,kind)
    dt=T/steps
    u=math.exp(sigma*math.sqrt(dt)); d=1/u
    p=(math.exp(r*dt)-d)/(u-d)
    if not 0<=p<=1:
        raise ValueError("CRR probability outside [0,1]; increase steps")
    j=np.arange(steps+1)
    terminal=S*np.exp((2*j-steps)*math.log(u))
    values=np.maximum((1 if kind=="call" else -1)*(terminal-K),0)
    for _ in range(steps):
        values=math.exp(-r*dt)*((1-p)*values[:-1]+p*values[1:])
    return float(values[0])


def monte_carlo(S,K,T,r,sigma,n=100000,seed=42,kind="call"):
    """Independent terminal GBM draws; normal approximation CI for mean."""
    _check(S,K,T,r,sigma,kind)
    if not isinstance(n,int) or n<2:
        raise ValueError("n >= 2 required")
    z=np.random.default_rng(seed).standard_normal(n)
    st=S*np.exp((r-sigma**2/2)*T+sigma*math.sqrt(T)*z)
    pv=math.exp(-r*T)*np.maximum((1 if kind=="call" else -1)*(st-K),0)
    mean=float(pv.mean()); se=float(pv.std(ddof=1)/math.sqrt(n))
    return dict(price=mean,se=se,ci_low=mean-1.96*se,ci_high=mean+1.96*se)


def implied_vol(price,S,K,T,r,kind="call"):
    _check(S,K,T,r,0,kind)
    low=black_scholes(S,K,T,r,0,kind)
    high=S if kind=="call" else K*math.exp(-r*T)
    if not math.isfinite(price) or T<=0 or not low<=price<high:
        raise ValueError("Price outside finite-volatility bounds or invalid expiry")
    if price==low:
        return 0.
    hi=1.
    while black_scholes(S,K,T,r,hi,kind)<price:
        hi*=2
    return brentq(lambda v:black_scholes(S,K,T,r,v,kind)-price,0,hi)


def hedge_experiment(S,K,T,r,sigma,steps,n=5000,seed=42):
    """Self-financing call replication; risk-neutral simulated paths, no costs."""
    _check(S,K,T,r,sigma,"call")
    if T<=0 or sigma<=0 or steps<1 or n<2:
        raise ValueError("Positive maturity, volatility and steps required")
    dt=T/steps
    rng=np.random.default_rng(seed)
    spot=np.full(n,float(S))
    delta=np.full(n,greeks(S,K,T,r,sigma)["delta"])
    cash=black_scholes(S,K,T,r,sigma)-delta*spot
    for i in range(1,steps+1):
        spot*=np.exp((r-sigma**2/2)*dt+sigma*math.sqrt(dt)*rng.standard_normal(n))
        cash*=math.exp(r*dt)
        if i<steps:
            rem=T-i*dt
            new=norm.cdf((np.log(spot/K)+(r+sigma**2/2)*rem)/(sigma*math.sqrt(rem)))
            cash-=(new-delta)*spot; delta=new
    return cash+delta*spot-np.maximum(spot-K,0)
