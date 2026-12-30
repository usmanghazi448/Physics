
import os,sys; sys.path.insert(0,os.environ['CC']+'/crab')
import time,pickle,numpy as np,pandas as pd,torch,warnings; warnings.filterwarnings("ignore")
C=os.environ["CC"]; TH=int(os.environ.get("TH","1")); torch.set_num_threads(TH)
from kingcrab import CrabNet; from crab_optim import SWA; from crab_utils import Lamb,Lookahead,RobustL1
from torch.optim.lr_scheduler import CyclicLR
from pymatgen.core import Element
A=pd.read_pickle(C+"/A.pkl"); task=A.task.values; y=A.y.values; ty=np.where(task==0,y,np.log1p(y)).astype("float32")
def folds(seed=0,k=5):
    g=A.sys.values; u=np.array(sorted(set(g))); return pd.Series(np.random.RandomState(seed).permutation(len(u))%k,index=u).loc[g].values
fo=folds(); P=[[(Element(p.split(":")[0]).Z,float(p.split(":")[1])) for p in k.split("|")] for k in A.key]; L=max(map(len,P))
SR=np.zeros((len(A),L),"int64"); FR=np.zeros((len(A),L),"float32")
for i,p in enumerate(P):
    p=sorted(p,key=lambda q:-q[1]); s=sum(q[1] for q in p)
    for j,(z,f) in enumerate(p): SR[i,j]=z; FR[i,j]=f/s
def train(t,i,seed,epochs=300,limit=None,sub=None):
    torch.manual_seed(seed); rng=np.random.RandomState(seed); tr=np.where((fo!=i)&(task==t)&(np.ones(len(A),bool) if sub is None else sub))[0]
    S=np.array(sorted(set(A.sys.values[tr]))); vs=set(rng.permutation(S)[:int(.1*len(S))]); iv=np.array([s in vs for s in A.sys.values[tr]]); va,tn=tr[iv],tr[~iv]
    mu,sd=float(ty[tn].mean()),float(ty[tn].std()); bs=int(2**round(np.log2(len(tn))-4)); bs=min(max(bs,128),4096); lm=int((SR[tr]>0).sum(1).max())
    m=CrabNet(out_dims=3,d_model=512,N=3,heads=4,compute_device=torch.device("cpu")); opt=SWA(Lookahead(base_optimizer=Lamb(params=m.parameters())))
    from collections import OrderedDict
    for o_ in(opt,opt.optimizer):
        for h in("_optimizer_step_pre_hooks","_optimizer_step_post_hooks"):
            if not hasattr(o_,h): setattr(o_,h,OrderedDict())
    nb=int(np.ceil(len(tn)/bs)); 
    def setlr(k):  # triangular cycle, up for one epoch and down for one, as in the published code
        x=abs((k/nb)%2-1); l=1e-4+(6e-3-1e-4)*(1-x)
        o_=opt
        while o_ is not None:
            for g in o_.param_groups: g["lr"]=l
            o_=getattr(o_,"optimizer",None) or getattr(o_,"base_optimizer",None)
    setlr(0)
    s_,f_,z_=torch.tensor(SR),torch.tensor(FR),torch.tensor((ty-mu)/sd)
    def pred(ix):
        m.eval(); o=[]
        with torch.no_grad():
            for q in np.array_split(ix,max(1,len(ix)//512)): w=int((SR[q]>0).sum(1).max()); o.append(m(s_[q][:,:w],f_[q][:,:w])[:,0].numpy())
        m.train(); v=np.concatenate(o)*sd+mu; return np.maximum(v if t==0 else np.expm1(np.minimum(v,6)),0)
    m.train(); t0=time.time(); nst=0
    for ep in range(epochs):
        for q in np.array_split(rng.permutation(tn),nb):
            w=int((SR[q]>0).sum(1).max()); s,f=s_[q][:,:w],f_[q][:,:w]; f=torch.clamp(f*(1+torch.randn_like(f)*0.02),0,1); f=torch.where(s==0,torch.zeros_like(f),f); f=f/f.sum(1,keepdim=True)
            AC=os.environ.get('BF')=='1'
            with torch.autocast('cpu',dtype=torch.bfloat16,enabled=AC): o=m(s,f)
            o=o.float(); p_,un=o.chunk(2,dim=-1); loss=RobustL1(p_.reshape(-1),un.reshape(-1),z_[q]); loss.backward(); opt.step(); opt.zero_grad(); nst+=1; setlr(nst)
            if limit and nst>=limit: return (time.time()-t0)/nst,nb,bs
        if (ep+1)%2==0 and ep>=1:
            with torch.no_grad(): v=pred(va); e=float(np.abs((v if t==0 else np.log1p(v))-ty[va]).mean()); opt.update_swa(e)
            if not opt.minimum_found: opt.discard_count+=1
            if opt.discard_count>=3: break
    opt.swap_swa_sgd(); return m,pred,ep+1,time.time()-t0,float(np.abs(pred(va)-y[va]).mean())
if __name__=="__main__" and sys.argv[1]=="time":
    for t in(0,1): print("task",t,"s/step, steps/epoch, batch",train(t,0,0,limit=12),flush=True)

if __name__=="__main__" and sys.argv[1]=="cv":
    seed=int(sys.argv[2]); jobs=[(0,i,100) for i in range(5)]+([] if os.environ.get('ONLYGAP') else [(1,i,40) for i in range(5)])
    for t,i,cap in jobs:
        fn=f"{C}/crab/out/{t}_{i}_{seed}.pkl"
        if os.path.exists(fn): continue
        m,pred,ep,sec,vm=train(t,i,seed,epochs=cap); te=np.where((fo==i)&(task==t))[0]; p=pred(te); o={"p":(te,p),"epochs":ep,"sec":sec,"val":vm}
        if t==0: c=np.where((fo==i)&(task==1))[0]; o["sc"]=(c,pred(c))
        pickle.dump(o,open(fn,"wb")); print(t,i,"epochs",ep,"min",round(sec/60,1),"val",round(vm,3),"test",round(float(np.abs(p-y[te]).mean()),3),flush=True)
