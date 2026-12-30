"""Step 8. External test and retraining without the 218 doubtful labels."""
import os,sys; exec(open(os.environ["CC"]+"/core.py").read())
import pickle
from sklearn.ensemble import ExtraTreesRegressor as ET
OUT=C+"/post"; os.makedirs(OUT+"/lock",exist_ok=True); fo=folds("group"); XE=pd.read_pickle(C+"/XEXT.pkl").values.astype("float32"); NA=len(A)
XF=np.c_[XA,pd.read_pickle(C+"/DP.pkl").loc[A.key].values.astype("float32")]; dr=set(pd.read_pickle(C+"/drop2.pkl")); keep=~((task==0)&A.key.isin(dr).values)
def once(n,f):
    p=f"{OUT}/{n}.pkl"
    if os.path.exists(p): return
    try: os.close(os.open(f"{OUT}/lock/{n}",os.O_CREAT|os.O_EXCL))
    except FileExistsError: return
    o=f(); pickle.dump(o,open(p+".tmp","wb")); os.replace(p+".tmp",p)
def ext(md,sd):
    global XA
    if md=="et":
        i=np.where(task==1)[0]; return np.expm1(ET(300,max_features=1/3,n_jobs=1,random_state=sd).fit(XA[i],ty[i]).predict(XE))
    B=XA; XA=np.r_[B,XE]; trs={t:np.where(task==t)[0] for t in(0,1)}; trs=trs if md=="uw" else {1:trs[1]}
    m,p,c,_=train(trs,"uw",sd); o=p(np.arange(NA,NA+len(XE)),1); XA=B; return o
def cl(md,i,sd):
    tr=(fo!=i)&keep; te=np.where((fo==i)&(task==0))[0]; a={t:np.where(tr&(task==t))[0] for t in(0,1)}
    if md.startswith("et"): X=XA if md=="et142" else XF; return te,np.maximum(ET(300,max_features=1/3,n_jobs=1,random_state=sd).fit(X[a[0]],ty[a[0]]).predict(X[te]),0)
    m,p,c,_=train(a if md=="uw" else {0:a[0]},"uw",sd); return te,p(te,0)
for sd in range(5):
    for md in("et","stl1","uw"): once(f"ext_{md}_{sd}",lambda:ext(md,sd))
for sd in range(3):
    for i in range(5):
        for md in("et142","et157","stl0","uw"): once(f"cl2_{md}_{i}_{sd}",lambda:cl(md,i,sd))
print("done")
