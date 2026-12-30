# Nested tuning (inner 20% of training systems) and label-sensitivity runs. Two workers share lock files.
import os,sys; exec(open(os.environ["CC"]+"/core.py").read())
import pickle,json
from sklearn.ensemble import ExtraTreesRegressor as ET
import lightgbm as lgb
OUT=C+"/tune"; os.makedirs(OUT,exist_ok=True); os.makedirs(OUT+"/lock",exist_ok=True)
DP=pd.read_pickle(C+"/DP.pkl"); XB=XA.copy(); XF=np.c_[XA,DP.loc[A.key].values.astype("float32")]; fo=folds("group"); S_=A.sys.values
inv=lambda v,t: np.maximum(v if t==0 else np.expm1(np.minimum(v,6)),0)
class N2(nn.Module):
    def __init__(s,d,w,dep,p):
        super().__init__(); L=[]
        for j in range(dep): L+=[nn.Linear(d if j==0 else w,w),nn.SiLU(),nn.Dropout(p)]
        s.trunk=nn.Sequential(*L); s.heads=nn.ModuleList([nn.Sequential(nn.Linear(w,64),nn.SiLU(),nn.Linear(64,1)) for _ in range(2)]); s.logv=nn.Parameter(torch.zeros(2))
    def forward(s,x,t): return s.heads[t](s.trunk(x)).squeeze(-1)
def fit(trs,cf,seed,X):
    torch.manual_seed(seed); rng=np.random.RandomState(seed); al=np.concatenate(list(trs.values())); mu,sd=X[al].mean(0),X[al].std(0)+1e-6; f=lambda i:torch.tensor(np.clip((X[i]-mu)/sd,-6,6))
    D={t:(f(i),torch.tensor((ty[i]-ty[i].mean())/ty[i].std()),ty[i].mean(),ty[i].std()) for t,i in trs.items()}
    m=N2(X.shape[1],cf["w"],cf["dep"],cf["p"]); opt=torch.optim.AdamW(m.parameters(),lr=cf["lr"],weight_decay=cf["wd"]); sch=torch.optim.lr_scheduler.OneCycleLR(opt,cf["lr"],total_steps=cf["st"],pct_start=.1); lf=nn.SmoothL1Loss(); bs=(128,256)
    for _ in range(cf["st"]):
        L={}
        for t,(x,z,_a,_b) in D.items(): b=torch.from_numpy(rng.randint(0,len(z),bs[t])); L[t]=lf(m(x[b],t),z[b])
        opt.zero_grad(); (sum(L.values()) if len(L)==1 else sum(torch.exp(-m.logv[t])*L[t]+.5*m.logv[t] for t in L)).backward(); opt.step(); sch.step()
    m.eval()
    def pred(i,t):
        with torch.no_grad(): return inv(m(f(i),t).numpy()*D[t][3]+D[t][2],t)
    return pred
r=np.random.RandomState(7); NC=[dict(w=256,dep=2,p=.1,lr=2e-3,wd=1e-2,st=2000)]
while len(NC)<8: NC.append(dict(w=int(r.choice([128,256,512])),dep=int(r.choice([2,3])),p=float(r.choice([0,.1,.2,.3])),lr=float(r.choice([5e-4,1e-3,2e-3,4e-3])),wd=float(r.choice([1e-3,1e-2,1e-1])),st=int(r.choice([2000,4000,8000]))))
EC=[dict(max_features=1/3,min_samples_leaf=1)]+[dict(max_features=a,min_samples_leaf=b) for a,b in((.2,1),(.5,1),(.8,1),(.5,2))]
LC=[dict(num_leaves=int(r.choice([31,63,127])),learning_rate=float(r.choice([.02,.05])),n_estimators=int(r.choice([500,1000,2000])),min_child_samples=int(r.choice([5,10,20])),colsample_bytree=float(r.choice([.3,.5,.8])),subsample=.8,subsample_freq=1,reg_lambda=float(r.choice([0,1,10]))) for _ in range(6)]
if len(sys.argv)>2: json.dump(dict(NC=NC,EC=EC,LC=LC),open(OUT+"/grid.json","w")); sys.exit()
def inner(i):
    tr=fo!=i; u=np.array(sorted(set(S_[tr]))); v=set(np.random.RandomState(50+i).permutation(u)[:int(.2*len(u))]); iv=tr&np.array([s in v for s in S_]); return tr&~iv,iv
def once(name,fn):
    p=f"{OUT}/{name}.pkl"
    if os.path.exists(p): return
    try: os.close(os.open(f"{OUT}/lock/{name}",os.O_CREAT|os.O_EXCL))
    except FileExistsError: return
    o=fn(); pickle.dump(o,open(p+".tmp","wb")); os.replace(p+".tmp",p)
ix=lambda m,t: np.where(m&(task==t))[0]; mae=lambda p,q: float(abs(p-y[q]).mean()); lm=lambda p,q: float(abs(np.log1p(p)-np.log1p(y[q])).mean())
def tree(kind,cf,X,a,b,t,seed):
    m=ET(300,n_jobs=1,random_state=seed,**cf) if kind=="et" else lgb.LGBMRegressor(random_state=seed,n_jobs=1,verbose=-1,**cf)
    m.fit(X[a],ty[a]); return [inv(m.predict(X[q]),t) for q in b]
# A. sensitivity to the zero labels (three seeds, original and extended descriptors)
G=pd.read_pickle(C+"/gapcls.pkl").set_index("key")["cls"]; cl=A.key.map(G).values; fin=(task==1)|(y>0); sus=(task==0)&(y==0)&np.isin(cl.astype(str),["closed shell","open shell, balanced"]); SUB={"finite":fin,"clean":~sus}
def sens(sn,i,sd,md,xn):
    def g():
        X=XB if xn=="base" else XF; tr=(fo!=i)&SUB[sn]; te=(fo==i); q=ix(te,0); c=ix(te,1); a={t:ix(tr,t) for t in(0,1)}
        if md=="et": p,pc=tree("et",EC[0],X,a[0],[q,c],0,sd); return {0:(q,p),"sc":(c,pc)}
        pr=fit(a if md=="uw" else {0:a[0]},NC[0],sd,X); o={0:(q,pr(q,0)),"sc":(c,pr(c,0))}
        if md=="uw": o[1]=(c,pr(c,1))
        return o
    return g
for sd in(0,1,2):
    for sn in SUB:
        for i in range(5):
            for xn in("base","both"):
                for md in(("et","stl0","uw") if sn=="finite" else ("et","uw")): once(f"sens_{sn}_{i}_{sd}_{md}_{xn}",sens(sn,i,sd,md,xn))
# B. inner search on the extended descriptors
def nnin(i,md,j):
    def g():
        a,v=inner(i); trs={0:ix(a,0),1:ix(a,1)}; trs=trs if md=="uw" else {int(md[3]):trs[int(md[3])]}; pr=fit(trs,NC[j],0,XF); return {t:mae(pr(ix(v,t),t),ix(v,t)) for t in trs}
    return g
def trin(i,k,t,j):
    def g(): a,v=inner(i); return mae(tree(k,(EC if k=="et" else LC)[j],XF,ix(a,t),[ix(v,t)],t,0)[0],ix(v,t))
    return g
for i in range(5):
    for t in(0,1):
        for j in range(len(LC)): once(f"in_lgb{t}_{i}_{j}",trin(i,"lgb",t,j))
        for j in range(len(EC)): once(f"in_et{t}_{i}_{j}",trin(i,"et",t,j))
    for j in range(len(NC)):
        for md in("stl0","stl1","uw"): once(f"in_{md}_{i}_{j}",nnin(i,md,j))
import time
# C. refit the chosen setting on the whole outer training part
need=[f"in_{k}{t}_{i}_{j}" for i in range(5) for t in(0,1) for k,L in(("lgb",LC),("et",EC)) for j in range(len(L))]+[f"in_{m}_{i}_{j}" for i in range(5) for j in range(len(NC)) for m in("stl0","stl1","uw")]
while not all(os.path.exists(f"{OUT}/{n}.pkl") for n in need): time.sleep(10)
L=lambda n: pickle.load(open(f"{OUT}/{n}.pkl","rb"))
for sd in(0,1,2):
    for i in range(5):
        tr,te=fo!=i,fo==i
        for t in(0,1):
            for k,Lst in(("lgb",LC),("et",EC)):
                j=int(np.argmin([L(f"in_{k}{t}_{i}_{q}") for q in range(len(Lst))])); once(f"fin_{k}{t}_{i}_{sd}",lambda:{"j":j,t:(ix(te,t),tree(k,Lst[j],XF,ix(tr,t),[ix(te,t)],t,sd)[0])})
            j=int(np.argmin([L(f"in_stl{t}_{i}_{q}")[t] for q in range(len(NC))])); once(f"fin_stl{t}_{i}_{sd}",lambda:{"j":j,t:(ix(te,t),fit({t:ix(tr,t)},NC[j],sd,XF)(ix(te,t),t))})
            j=int(np.argmin([L(f"in_uw_{i}_{q}")[t] for q in range(len(NC))])); once(f"fin_uw{t}_{i}_{sd}",lambda:{"j":j,t:(ix(te,t),fit({0:ix(tr,0),1:ix(tr,1)},NC[j],sd,XF)(ix(te,t),t))})
print("all done")
