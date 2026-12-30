"""Step 9. Collect the out-of-fold predictions of every run into the tables in results/predictions."""
import os,pickle,numpy as np,pandas as pd
C=os.environ["CC"]; O="results/predictions"; os.makedirs(O,exist_ok=True)
A=pd.read_pickle(C+"/A.pkl"); N=len(A); L=lambda p: pickle.load(open(p,"rb"))
g=A.sys.values; u=np.array(sorted(set(g))); fold=pd.Series(np.random.RandomState(0).permutation(len(u))%5,index=u).loc[g].values
base=lambda t: pd.DataFrame({"composition":A.key[A.task==t],"fold":fold[A.task==t]})
def put(D,name,t,get,seeds):
    for s in seeds:
        v=np.full(N,np.nan)
        for i in range(5): b,p=get(i,s); v[b]=p
        D[f"{name}_s{s}"]=v[(A.task==t).values].round(4)
R=L(C+"/et5.pkl"); T=L
for t,nm in((0,"band_gap"),(1,"tc")):
    D=base(t)
    for f,n in(("base","trees_142"),("both","trees_157")): put(D,n,t,lambda i,s:R[("group",i,s,f,t)]["p"],range(5))
    for m,n in((f"stl{t}","single_task_142"),("eq","multi_task_equal_142"),("uw","multi_task_uncertainty_142"),("pc","multi_task_surgery_142")): put(D,n,t,lambda i,s:L(f"{C}/runs/group_{i}_{s}_{m}_None_1.0.pkl")["pred"][t],range(5))
    for m,n in((f"stl{t}","single_task_157"),("uw","multi_task_uncertainty_157")): put(D,n,t,lambda i,s:L(f"{C}/dope/{i}_{s}_{m}.pkl")[t],range(5))
    for m,n in(("et","tuned_trees"),("lgb","tuned_lightgbm"),("stl","tuned_single_task"),("uw","tuned_multi_task")): put(D,n,t,lambda i,s:L(f"{C}/tune/fin_{m}{t}_{i}_{s}.pkl")[t],range(3))
    put(D,"crabnet",t,lambda i,s:L(f"{C}/crab/out/{t}_{i}_{s}.pkl")["p"],range(3)); D.to_csv(f"{O}/{nm}_grouped.csv.gz",index=False)
    D=base(t)
    for p in(("mpgap","eform","logK","shuffle") if t==0 else("debye","logKs","shuffle")):
        for fr in(1.0,.25,.05):
            def get(i,s): o=L(f"{C}/ctrl/{t}_{p}_{fr}_{i}_{s}.pkl"); return o["te"],o["p"]
            put(D,f"partner_{p}_{fr}",t,get,range(5))
    for fr in(1.0,.25,.05):
        tag=(lambda m:f"{m}_None_1.0") if fr==1 else (lambda m:f"{m}_{t}_{fr}")
        for m,n in((f"stl{t}","single_task"),("uw","partner_other_task")): put(D,f"{n}_{fr}",t,lambda i,s:L(f"{C}/runs/group_{i}_{s}_{tag(m)}.pkl")["pred"][t],range(5))
    D.to_csv(f"{O}/{nm}_controls.csv.gz",index=False)
X=pd.read_pickle(C+"/EXTF.pkl"); D=pd.DataFrame({"composition":X.key,"supercon2_tc_K":X["median"],"papers":X["size"],"new_chemical_system":X.newsys})
for m,n in(("et","trees"),("stl1","single_task"),("uw","multi_task")):
    for s in range(5): D[f"{n}_s{s}"]=np.round(L(f"{C}/post/ext_{m}_{s}.pkl"),4)
D.to_csv(O+"/external_supercon2.csv",index=False); print("written",os.listdir(O))
