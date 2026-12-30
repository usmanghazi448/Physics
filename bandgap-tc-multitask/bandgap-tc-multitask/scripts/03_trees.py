"""Step 3. Extremely randomized trees with 142 and 157 descriptors."""
import os,sys,pickle,time,glob
C=os.environ["CC"]; exec(open(C+"/core.py").read())
from sklearn.ensemble import ExtraTreesRegressor as ET
DP=pd.read_pickle(C+"/DP.pkl"); XP=DP.loc[A.key].values.astype("float32"); names=list(DP.columns)
irr=[names.index(n) for n in("mean_noninteger","max_noninteger","min_fraction","minor_fraction","n_minor","formula_multiplier","mixing_entropy")]; chg=[j for j in range(len(names)) if j not in irr]
F={"base":XA,"both":np.c_[XA,XP],"charge":np.c_[XA,XP[:,chg]],"irregular":np.c_[XA,XP[:,irr]]}
cup=np.array([("Cu" in s.split("-")) and ("O" in s.split("-")) for s in A.sys]); inv=lambda v,t: np.maximum(v if t==0 else np.expm1(np.minimum(v,6)),0)
FO={k:folds(k) for k in("group","random")}; out=C+"/et5.pkl"; R=pickle.load(open(out,"rb")) if os.path.exists(out) else {}
jobs=[("group",i,s,f,t) for s in range(5) for f in("base","both") for i in range(5) for t in(0,1)]+[("cuprate",0,s,f,1) for s in range(5) for f in("base","both")]+[("group",i,s,f,t) for s in(0,1,2) for f in("charge","irregular") for i in range(5) for t in(0,1)]+[("random",i,s,"base",t) for s in range(5) for i in range(5) for t in(0,1)]+[("random",i,s,"both",t) for s in(0,1) for i in range(5) for t in(0,1)]
t0=time.time()
for n,(k,i,s,f,t) in enumerate(jobs):
    if (k,i,s,f,t) in R: continue
    te=(FO[k]==i) if k!="cuprate" else cup&(task==1); a=np.where((~te if k!="cuprate" else ~cup)&(task==t))[0]; b=np.where(te&(task==t))[0]
    m=ET(300,max_features=1/3,n_jobs=1,random_state=s).fit(F[f][a],ty[a]); e={"p":(b,inv(m.predict(F[f][b]),t))}
    if k=="group" and t==0: o=np.where(te&(task==1))[0]; e["sc"]=(o,inv(m.predict(F[f][o]),0))
    if f=="both": e["imp"]=m.feature_importances_[-len(names):]
    R[(k,i,s,f,t)]=e
    if n%20==0: pickle.dump(R,open(out,"wb")); print(n,len(jobs),round((time.time()-t0)/60,1),flush=True)
pickle.dump(R,open(out,"wb")); print("done")
