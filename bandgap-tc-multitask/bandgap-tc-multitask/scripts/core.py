
import os,sys,time,numpy as np,pandas as pd,torch,torch.nn as nn,warnings;warnings.filterwarnings("ignore")
torch.set_num_threads(1)
C=os.environ.get("CC"); A=pd.read_pickle(C+"/A.pkl"); XD=pd.read_pickle(C+"/X.pkl")
XA=XD.loc[A.key].values.astype("float32"); task=A.task.values; y=A.y.values; ty=np.where(task==0,y,np.log1p(y)).astype("float32")
def folds(kind,seed=0,k=5):
    g=(A.key if kind=="random" else A.sys).values; u=np.array(sorted(set(g))); r=np.random.RandomState(seed).permutation(len(u))%k
    return np.array([dict(zip(u,r))[0]]) if False else pd.Series(r,index=u).loc[g].values
class Net(nn.Module):
    def __init__(s,d,h=256,p=0.1):
        super().__init__(); s.trunk=nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Dropout(p),nn.Linear(h,h),nn.SiLU(),nn.Dropout(p))
        s.heads=nn.ModuleList([nn.Sequential(nn.Linear(h,64),nn.SiLU(),nn.Linear(64,1)) for _ in range(2)]); s.logv=nn.Parameter(torch.zeros(2))
    def forward(s,x,t): return s.heads[t](s.trunk(x)).squeeze(-1)
def train(trs,mode,seed,steps=2000,bs=(128,256)):
    """trs: {task: row idx}; mode eq|uw|pc (ignored for one task). Same steps and per-task batch for every variant."""
    torch.manual_seed(seed); rng=np.random.RandomState(seed); al=np.concatenate(list(trs.values()))
    mu,sd=XA[al].mean(0),XA[al].std(0)+1e-6; f=lambda i:torch.tensor(np.clip((XA[i]-mu)/sd,-6,6))
    D={t:(f(i),torch.tensor((ty[i]-ty[i].mean())/ty[i].std()),ty[i].mean(),ty[i].std()) for t,i in trs.items()}
    m=Net(XA.shape[1]); opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps,pct_start=.1)
    lf=nn.SmoothL1Loss(); tp=list(m.trunk.parameters()); cos=[]
    for st in range(steps):
        L={}
        for t,(x,z,_,_) in D.items():
            b=torch.from_numpy(rng.randint(0,len(z),bs[t])); L[t]=lf(m(x[b],t),z[b])
        opt.zero_grad()
        if len(L)==2 and (mode=="pc" or st%50==0):
            g=[torch.cat([q.flatten() for q in torch.autograd.grad(L[t],tp,retain_graph=True)]) for t in(0,1)]; dot=g[0]@g[1]; cos.append((dot/(g[0].norm()*g[1].norm()+1e-12)).item())
        if len(L)==1: sum(L.values()).backward()
        elif mode=="uw": sum(torch.exp(-m.logv[t])*L[t]+.5*m.logv[t] for t in L).backward()
        else: sum(L.values()).backward()
        if mode=="pc" and len(L)==2 and dot<0:
            h=(g[0]-dot/(g[1]@g[1])*g[1])+(g[1]-dot/(g[0]@g[0])*g[0]); o=0
            for q in tp: q.grad=h[o:o+q.numel()].view_as(q).clone(); o+=q.numel()
        opt.step(); sch.step()
    m.eval()
    def pred(i,t):
        with torch.no_grad(): v=m(f(i),t).numpy()*D[t][3]+D[t][2]
        return np.maximum(v if t==0 else np.expm1(np.minimum(v,6)),0)
    return m,pred,cos,(mu,sd)
