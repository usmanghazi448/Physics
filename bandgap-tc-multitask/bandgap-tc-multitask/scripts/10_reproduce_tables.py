"""Recompute the main errors of the paper from the saved predictions. Needs only step 1; no training."""
import os,numpy as np,pandas as pd
C=os.environ["CC"]; O="results/predictions/"; A=pd.read_pickle(C+"/A.pkl")
for t,nm,un in((0,"band_gap","eV"),(1,"tc","K")):
    lab=A[A.task==t].set_index("key").y
    for part in("grouped","controls"):
        D=pd.read_csv(f"{O}{nm}_{part}.csv.gz"); y=D.composition.map(lab).values; assert not np.isnan(y).any()
        P={}
        for c in D.columns[2:]: P.setdefault(c.rsplit("_s",1)[0],[]).append(D[c].values)
        if part=="grouped": P["average_of_four_tuned"]=[np.mean([np.mean(P[k],0) for k in("tuned_trees","tuned_lightgbm","tuned_single_task","crabnet")],0)]
        r=pd.DataFrame({k:[np.mean([abs(p-y).mean() for p in v]),np.mean([((p-y)**2).mean()**.5 for p in v]),np.mean([1-((p-y)**2).sum()/((y-y.mean())**2).sum() for p in v]),len(v)] for k,v in P.items()},index=[f"MAE ({un})",f"RMSE ({un})","R2","seeds"]).T
        if part=="controls":
            b={f:r.loc[f"single_task_{f}"].iloc[0] for f in("1.0","0.25","0.05")}; r["change vs single task (%)"]=[100*(m/b[k.rsplit("_",1)[1]]-1) for k,m in r.iloc[:,0].items()]
        print(f"\n{nm}, {part}\n",r.round(3).to_string())
D=pd.read_csv(O+"external_supercon2.csv"); y=D.supercon2_tc_K.values
print("\nexternal superconductors, MAE (K): all, unseen systems")
for k in("trees","single_task","multi_task"):
    e=np.mean([abs(D[f"{k}_s{s}"]-y) for s in range(5)],0); print(k,round(e.mean(),2),round(e[D.new_chemical_system].mean(),2))
