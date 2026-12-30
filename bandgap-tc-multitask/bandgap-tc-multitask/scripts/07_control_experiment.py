# Control experiment: same main task, folds, seeds, steps and network; only the partner task changes.
import os,sys; exec(open(os.environ["CC"]+"/core.py").read())
import pickle
Q=pd.read_pickle(C+"/PART.pkl"); XX=pd.concat([XD,pd.read_pickle(C+"/XPART.pkl")]); fo0=folds("group"); smap=dict(zip(A.sys,fo0))
new=sorted(set(Q.sys)-set(smap)); smap.update(zip(new,np.random.RandomState(11).permutation(len(new))%5))
OUT=C+"/ctrl"; os.makedirs(OUT+"/lock",exist_ok=True); a_key,a_y,a_ty,a_task,NA=A.key.values,y.copy(),ty.copy(),task.copy(),len(A); XA0=XA.copy()
CF=[(0,p,fr) for fr in(1.0,.05,.25) for p in("mpgap","eform","logK","shuffle")]+[(1,p,fr) for fr in(1.0,.05,.25) for p in("debye","logKs","shuffle")]
for sd in range(5):
  for mt,pn,fr in CF:
    for i in range(5):
        nm=f"{mt}_{pn}_{fr}_{i}_{sd}"; fn=f"{OUT}/{nm}.pkl"
        if os.path.exists(fn): continue
        try: os.close(os.open(f"{OUT}/lock/{nm}",os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        pt=1-mt; mi=np.where((fo0!=i)&(a_task==mt))[0]
        if fr<1: mi=np.random.RandomState(100*i+sd).permutation(mi)[:max(20,int(fr*len(mi)))]
        if pn=="shuffle":
            pi=np.where((fo0!=i)&(a_task==pt))[0]; Xp=XA0[pi]; yp=np.random.RandomState(500+sd).permutation(a_ty[pi])
        else:
            q=Q[Q.part==pn]; q=q[q.sys.map(smap).values!=i]; Xp=XX.loc[q.key].values.astype("float32"); yp=q.y.values.astype("float32")
        XA=np.r_[XA0,Xp]; ty=np.r_[a_ty,yp].astype("float32")
        trs={mt:mi,pt:np.arange(NA,NA+len(yp))}; trs={0:trs[0],1:trs[1]}
        m,p,c,_=train(trs,"uw",sd); te=np.where((fo0==i)&(a_task==mt))[0]
        pickle.dump({"te":te,"p":p(te,mt),"cos":c,"logv":m.logv.detach().numpy(),"npart":len(yp)},open(fn+".tmp","wb")); os.replace(fn+".tmp",fn)
print("done")
