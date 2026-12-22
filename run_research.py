"""Reproduce reference experiments. External data are optional and user-supplied."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss,roc_auc_score,log_loss
from sklearn.model_selection import train_test_split
from quant_research import derivatives as d, fx, energy, credit

ROOT=Path(__file__).resolve().parent
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","svg.hashsalt":"quant","figure.dpi":120})

def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/name,metadata={"Date":None})
    plt.close(fig)

def dump(data,out):
    (out/"metrics.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")

def output(project,root):
    dest=root/project/"results"
    dest.mkdir(parents=True,exist_ok=True)
    return dest

def derivatives(root):
    out=output("01-derivatives-research",root)
    a=(100,100,1,.05,.2)
    bs=d.black_scholes(*a)
    rows=[]
    for n in [100,1000,10000,100000,1000000]:
        rows.append({"draws":n,**d.monte_carlo(*a,n=n)})
    mc=pd.DataFrame(rows)
    tree=pd.DataFrame({"steps":[25,50,100,200,500,1000]})
    tree["price"]=[d.binomial(*a,steps=int(n)) for n in tree.steps]
    hedge=pd.DataFrame({"steps":[12,52,252]})
    errs=[d.hedge_experiment(*a,steps=int(n),n=10000) for n in hedge.steps]
    hedge["rmse"]=[np.sqrt(np.mean(e**2)) for e in errs]
    hedge["mean_error"]=[e.mean() for e in errs]
    mc.to_csv(out/"monte_carlo.csv",index=False); tree.to_csv(out/"binomial.csv",index=False); hedge.to_csv(out/"hedge.csv",index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    ax[0].errorbar(mc.draws,mc.price,yerr=1.96*mc.se,fmt="o-",capsize=3,label="MC 95% CI")
    ax[0].axhline(bs,color="#00897b",ls="--",label="Black-Scholes")
    ax[0].set(xscale="log",xlabel="Independent draws",ylabel="Call value",title="Monte Carlo benchmark"); ax[0].legend()
    ax[1].plot(tree.steps,abs(tree.price-bs),marker="o",color="#2457a7"); ax[1].set(xscale="log",yscale="log",xlabel="CRR steps",ylabel="Absolute pricing error",title="Binomial convergence")
    save(fig,out,"convergence.svg")
    fig,ax=plt.subplots(figsize=(6,3.5)); ax.plot(hedge.steps,hedge.rmse,marker="o",color="#2457a7"); ax.set(xscale="log",xlabel="Rebalances per year",ylabel="Terminal replication RMSE",title="Discrete delta hedging — simulated GBM"); save(fig,out,"hedging.svg")
    dump({"data":"Analytic / simulated GBM, seed 42","black_scholes_call":bs,"black_scholes_put":d.black_scholes(*a,kind="put"),"mc_1m":rows[-1],"crr_1000":float(tree.price.iloc[-1]),"implied_vol_roundtrip":d.implied_vol(bs,*a[:4]),"hedge_rmse":hedge.rmse.tolist()},out)

def fx_run(args,root):
    out=output("02-systematic-fx",root)
    external=args.fx_quotes is not None
    if external: q=pd.read_csv(args.fx_quotes); m=pd.read_csv(args.fx_macro)
    else: q,m=fx.demo_data()
    data="User-provided; point-in-time provenance not independently verified" if external else "Synthetic demonstration (seed 72); not real FX"
    panel=fx.prepare(q,m)
    out_df=fx.walk_forward(panel)
    out_df.to_csv(out/"predictions.csv",index=False)
    equity=np.r_[1.,out_df.equity.to_numpy()]
    dd=equity/np.maximum.accumulate(equity)-1
    dump({"data":data,"observations":len(out_df),"accuracy":{k:float((out_df[k]==out_df.actual).mean()) for k in ["baseline","logistic","forest"]},"logistic_brier":brier_score_loss(out_df.actual,out_df.probability),"round_trip_cost_bps_per_side":2,"net_cumulative_return":float(equity[-1]-1),"max_drawdown":float(dd.min()),"trades":int(out_df.logistic.sum())},out)
    fig,ax=plt.subplots(figsize=(8,3.6)); ax.plot(out_df.exit_date,out_df.equity,label="Logistic, long USD / flat"); ax.axhline(1,color="gray",ls="--",label="Flat"); ax.set(title="FX pipeline check — "+("external input" if external else "synthetic data"),ylabel="Normalized equity",xlabel="Exit date"); ax.legend(); save(fig,out,"equity.svg")

def energy_run(args,root):
    out=output("03-energy-optimization",root)
    data=pd.read_csv(args.gas or ROOT/"03-energy-optimization/data/original_sample.csv")
    dates=pd.to_datetime(data.Dates,format="mixed")
    p=pd.Series(data.Prices.to_numpy(),index=dates).sort_index()
    f=energy.forecast(p); f.to_csv(out/"forecast.csv")
    errors={k:float(np.abs(f[k]-f.actual).mean()) for k in ["seasonal_trend","last","seasonal_naive"]}
    # Scenario only: pretend original last six observations are a known forward curve.
    schedule,value=energy.optimize_storage(p.iloc[-6:],1000,500,500,holding_cost=.01,transaction_cost=.02)
    schedule.insert(0,"date",p.index[-6:]); schedule.to_csv(out/"storage.csv",index=False)
    dump({"data":"External input; provenance unverified" if args.gas else "Original 48 monthly sample; source and units unverified","holdout_months":len(f),"mae":errors,"storage_scenario_value":value,"storage_assumptions":"Known 6-period scenario, 1000 capacity, 500 per period rates, 0.01 holding per unit per period, 0.02 per unit transaction, zero initial/terminal inventory and discount"},out)
    fig,ax=plt.subplots(2,1,figsize=(8,6))
    for col in f: ax[0].plot(f.index,f[col],label=col)
    ax[0].set(title="One-step expanding-window predictions — unverified sample" if not args.gas else "One-step expanding-window predictions — external input",ylabel="Sample price units"); ax[0].legend(ncol=2)
    ax[1].step(schedule.date,schedule.inventory,where="post",label="Inventory",color="#00897b")
    ax[1].set(title="Known-curve storage scenario (not a backtest)",ylabel="Volume units"); ax[1].legend()
    save(fig,out,"forecast_storage.svg")

def credit_run(args,root):
    out=output("04-credit-risk",root)
    ex=pd.read_csv(ROOT/"04-credit-risk/data/original_sample.csv")
    legacy,ll=credit.segment(ex.fico_score,ex.default,5)
    legacy.to_csv(out/"original_sample_buckets.csv",index=False)
    dataset=pd.read_csv(args.credit) if args.credit else credit.demo_data()
    credit._validate(dataset.fico_score,dataset.default)
    train,test=train_test_split(dataset,test_size=.3,random_state=42,stratify=dataset.default)
    table,ll_train=credit.segment(train.fico_score,train.default,5,min_count=50)
    table.to_csv(out/"train_buckets.csv",index=False)
    regression=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
    regression.fit(train[["fico_score"]],train.default)
    pred={"dp_isotonic":credit.predict(test.fico_score,table),"logistic":regression.predict_proba(test[["fico_score"]])[:,1],"base_rate":np.full(len(test),train.default.mean())}
    metrics={name:{"auc":roc_auc_score(test.default,p),"brier":brier_score_loss(test.default,p),"log_loss":log_loss(test.default,p)} for name,p in pred.items()}
    pd.DataFrame({"fico_score":test.fico_score.to_numpy(),"default":test.default.to_numpy(),**pred}).to_csv(out/"test_predictions.csv",index=False)
    dump({"data":"External input; random split, provenance unverified" if args.credit else "Synthetic borrower data (seed 42), not genuine defaults","original_toy_sample_n":len(ex),"original_toy_optimal_loglik":ll,"train_n":len(train),"test_n":len(test),"metrics":metrics,"train_unconstrained_dp_loglik":ll_train},out)
    fig,ax=plt.subplots(figsize=(7,3.6)); x=np.arange(500,851); ax.step(x,credit.predict(x,table),where="post",label="DP + isotonic"); ax.plot(x,regression.predict_proba(pd.DataFrame({"fico_score":x}))[:,1],label="Logistic")
    ax.set(title="Probability of default — "+("external input" if args.credit else "synthetic borrowers"),xlabel="FICO-like score",ylabel="Estimated PD",ylim=(0,1)); ax.legend(); save(fig,out,"pd.svg")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fx-quotes"); p.add_argument("--fx-macro"); p.add_argument("--gas"); p.add_argument("--credit")
    p.add_argument("--output-root",type=Path,default=None,help="Required for external input; defaults to repository for demo")
    args=p.parse_args()
    if bool(args.fx_quotes)!=bool(args.fx_macro): p.error("Provide both FX inputs")
    if any([args.fx_quotes,args.gas,args.credit]) and (args.output_root is None or args.output_root.resolve()==ROOT): p.error("Use separate --output-root for external inputs")
    root=args.output_root or ROOT
    derivatives(root); fx_run(args,root); energy_run(args,root); credit_run(args,root)
    print("Reference experiments complete")

if __name__=="__main__": main()
