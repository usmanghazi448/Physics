"""Step 4. Networks with the 15 added descriptors."""
import os,sys,pickle
C=os.environ["CC"]; exec(open(C+"/core.py").read()); DP=pd.read_pickle(C+"/DP.pkl"); XA=np.c_[XA,DP.loc[A.key].values.astype("float32")]
fo=folds("group"); os.makedirs(C+"/dope",exist_ok=True)
for sd in range(5):
    for i in range(5):
        for md in("stl0","stl1","uw"):
            fn=f"{C}/dope/{i}_{sd}_{md}.pkl"
            if os.path.exists(fn): continue
            tr={t:np.where((fo!=i)&(task==t))[0] for t in(0,1)}
            if md!="uw": tr={int(md[3]):tr[int(md[3])]}
            m,p,c,_=train(tr,md,sd); o={t:(np.where((fo==i)&(task==t))[0],p(np.where((fo==i)&(task==t))[0],t)) for t in tr}
            if 0 in tr: q=np.where((fo==i)&(task==1))[0]; o["sc"]=(q,p(q,0))
            pickle.dump(o,open(fn+".tmp","wb")); os.replace(fn+".tmp",fn)
    print("seed",sd,flush=True)
