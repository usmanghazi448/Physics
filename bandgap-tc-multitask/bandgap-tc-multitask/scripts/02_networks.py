"""Step 2. Single-task and multi-task networks: grouped, random, cuprate-withheld, low-label and long runs. Start several copies to share the work."""
import os,sys; exec(open(os.environ["CC"]+"/core.py").read())
import pickle
jobs=[]
S=range(5)
for sd in S: jobs+=[("group",fo,sd,m,None,1.0) for fo in range(5) for m in("stl0","stl1","eq","uw","pc")]
for sd in S: jobs+=[("cuprate",0,sd,m,None,1.0) for m in("stl1","uw")]
for sd in S: jobs+=[("random",fo,sd,m,None,1.0) for fo in range(5) for m in("stl0","stl1","eq","uw","pc")]
for sd in S:
    for lt,frs in((0,(.05,.1,.25,.5)),(1,(.05,.25))): jobs+=[("group",fo,sd,m,lt,fr) for fo in range(5) for fr in frs for m in(f"stl{lt}","uw")]
for sd in S: jobs+=[("long",fo,sd,m,None,1.0) for fo in range(5) for m in("stl0","stl1","uw")]
cup=np.array([("Cu" in s.split("-")) and ("O" in s.split("-")) for s in A.sys]); FO={k:folds(k) for k in("group","random")}; FO["long"]=FO["group"]
os.makedirs(C+"/runs",exist_ok=True); os.makedirs(C+"/lock",exist_ok=True)
for (k,fo,sd,md,lt,fr) in jobs:
    nm=f"{k}_{fo}_{sd}_{md}_{lt}_{fr}"; fn=f"{C}/runs/{nm}.pkl"
    if os.path.exists(fn): continue
    try: os.close(os.open(C+"/lock/"+nm,os.O_CREAT|os.O_EXCL))
    except FileExistsError: continue
    te=(FO[k]==fo) if k!="cuprate" else (cup&(task==1)); trm=~te if k!="cuprate" else ~cup
    trs={t:np.where(trm&(task==t))[0] for t in(0,1)}
    if lt is not None:
        r=np.random.RandomState(100*fo+sd); trs[lt]=r.permutation(trs[lt])[:max(20,int(fr*len(trs[lt])))]
    if md.startswith("stl"): trs={int(md[3]):trs[int(md[3])]}
    m,p,c,sc=train(trs,md,sd,steps=8000 if k=="long" else 2000)
    out={"cos":c,"scale":sc,"logv":m.logv.detach().numpy(),"pred":{t:(np.where(te&(task==t))[0],p(np.where(te&(task==t))[0],t)) for t in trs if (te&(task==t)).any()}}
    if md=="uw" and k=="group" and lt is None: out["state"]=m.state_dict(); out["other"]=p(np.where(te)[0],0)
    pickle.dump(out,open(fn+".tmp","wb")); os.replace(fn+".tmp",fn)
