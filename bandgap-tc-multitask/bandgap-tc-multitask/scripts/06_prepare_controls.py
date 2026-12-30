"""Step 6. Partner datasets for the control experiment, the external test set and the list of excluded labels."""
import os
C=os.environ["CC"]   # work folder, see README
import glob,pickle,warnings,numpy as np,pandas as pd,matminer
warnings.filterwarnings("ignore"); D_=os.environ.get("DATA","data")
from pymatgen.core import Composition,Element
A=pd.read_pickle(C+"/A.pkl"); XD=pd.read_pickle(C+"/X.pkl")
base=os.path.dirname(matminer.__file__)
props=["Number","MendeleevNumber","AtomicWeight","MeltingT","Column","Row","CovalentRadius","Electronegativity","NsValence","NpValence","NdValence","NfValence","NValence","NsUnfilled","NpUnfilled","NdUnfilled","NfUnfilled","NUnfilled","GSvolume_pa","GSbandgap","GSmagmom","SpaceGroupNumber"]
def rd(p):
    v=[]
    for l in open(base+f"/utils/data_files/magpie_elementdata/{p}.table"):
        try: v.append(float(l.split()[0]))
        except Exception: v.append(np.nan)
    return np.array((v+[np.nan]*120)[:118])
P=np.stack([rd(p) for p in props],1); P=np.where(np.isnan(P),np.nanmean(P,0),P)
cols=[f"{s_} {p}" for s_ in("mean","avg_dev","min","max","range","mode") for p in props]+["n_elements","2-norm","3-norm","5-norm","7-norm","10-norm"]+[f"frac {o} valence" for o in"spdf"]
def feat(keys):
    rows=[]
    for k in keys:
        z=np.array([Element(x.split(":")[0]).Z-1 for x in k.split("|")]); f=np.array([float(x.split(":")[1]) for x in k.split("|")]); f=f/f.sum(); V=P[z]
        mean=f@V; ad=f@np.abs(V-mean); mn=V.min(0); mx=V.max(0); mode=V[f>=f.max()-1e-6].min(0); val=mean[8:12]
        rows.append(np.concatenate([mean,ad,mn,mx,mx-mn,mode,[len(f)]+[np.sum(f**p)**(1/p) for p in(2,3,5,7,10)],val/max(val.sum(),1e-9)]))
    return pd.DataFrame(np.array(rows),columns=cols,index=keys)[XD.columns]
def key(f):
    try:
        c=Composition(f).fractional_composition; d={str(e):round(v,4) for e,v in c.get_el_amt_dict().items() if v>1e-6}
        if any(k in("D","T") for k in d) or not d or max(Element(k).Z for k in d)>94: return None
        return "|".join(f"{k}:{d[k]}" for k in sorted(d))
    except Exception: return None
B=D_+"/CrabNet/data/"
def load(paths,name,n):
    d=pd.concat([pd.read_csv(p,keep_default_na=False) for p in paths]); d.columns=['formula','y'][:d.shape[1]]; d['y']=pd.to_numeric(d.y,errors='coerce'); d['key']=d.formula.map(key); d=d.dropna()
    g=d.groupby('key').y.median().reset_index(); full=len(g)
    if len(g)>n: g=g.sample(n,random_state=0)
    g['sys']=g.key.map(lambda k:"-".join(x.split(":")[0] for x in k.split("|"))); g['part']=name; print(name,'unique',full,'used',len(g),'shared comps with gap set',g.key.isin(A.key[A.task==0]).sum(),'with Tc set',g.key.isin(A.key[A.task==1]).sum(),'zero',(g.y==0).sum()); return g
n1=(A.task==1).sum(); n0=(A.task==0).sum()
T=[load([B+'matbench/mp_gap.csv'],'mpgap',n1),load([B+'matbench/mp_e_form.csv'],'eform',n1),load([B+'matbench/elasticity_log10(K_VRH).csv'],'logK',n1),
   load(glob.glob(B+'benchmark_data/aflow__ael_debye_temperature/*.csv'),'debye',n0),load([B+'matbench/elasticity_log10(K_VRH).csv'],'logKs',n0)]
Q=pd.concat(T,ignore_index=True); Q.to_pickle(C+'/PART.pkl'); XQ=feat(sorted(set(Q.key)-set(XD.index))); XQ.to_pickle(C+'/XPART.pkl'); print(Q.shape,XQ.shape,XQ.isna().sum().sum())

# ---- external superconductors (SuperCon2)
S=pd.read_csv(D_+"/SuperCon2/data/supercon2_v23.04.28_cleanup.csv",low_memory=False)
e=S.copy(); steps=[('rows',len(e))]
e=e[e.appliedPressure.isna()&e.formula.notna()&(e.criticalTemperatureUnit.astype(str).str.strip()=='K')]; steps.append(('ambient, formula, K',len(e)))
e=e[e.title.astype(str).str.contains('supercond',case=False)&~e.title.astype(str).str.contains('non-supercond|nonsupercond|under pressure|high pressure|pressure-induced',case=False)]; steps.append(('title about superconductivity, no pressure',len(e)))
e=e[~e['shape'].astype(str).str.contains('film|wire|tape',case=False)]; steps.append(('not film/wire',len(e)))
e['T']=pd.to_numeric(e.criticalTemperature,errors='coerce'); e=e[(e['T']>0)&(e['T']<=165)]
e['key']=e.formula.map(key); e=e.dropna(subset=['key']); e=e[e.key.str.count(r'\|')>=1]; steps.append(('parsed, at least two elements',len(e)))
e['paper']=e.doi.fillna(e.title); p=e.groupby(['key','paper'])['T'].median().reset_index(); q=p.groupby('key')['T'].agg(['median','min','max','size']).reset_index()
tk=dict(zip(A.key[A.task==1],A.y[A.task==1])); ts=set(A.sys[A.task==1])

th=e[~e.title.astype(str).str.contains('predict|first-principles|first principles|ab initio|theor|calculat|possible|proposed|hypothetical',case=False)]
p=th.groupby(['key','paper'])['T'].median().reset_index(); q2=p.groupby('key')['T'].agg(['median','min','max','size']).reset_index()
q2['ok']=(q2['max']-q2['min'])<=np.maximum(2,.2*q2['median']); q2['known']=q2.key.isin(tk); q2['sys']=q2.key.map(lambda k:"-".join(x.split(":")[0] for x in k.split("|"))); q2['newsys']=~q2.sys.isin(ts)
fr=q2.key.map(lambda k:[float(x.split(':')[1]) for x in k.split('|')]); q2['ratio']=fr.map(lambda v:max(v)/max(min(v),1e-6)); q2['cxo']=q2.sys.isin(['B-C-O-Y','B-Cu-O-Y'])
X_=q2[(q2['size']>=2)&q2.ok&~q2.known]; print(len(X_),'ratio>100:',X_[X_.ratio>100].key.tolist(),'misparsed:',X_[X_.cxo].key.tolist())
X_=X_[(X_.ratio<=100)&~X_.cxo].reset_index(drop=True); print('external final',len(X_),'new',X_.newsys.sum()); print(X_['median'].describe())
o=q2[q2.known&(q2['size']>=2)&q2.ok]; dv=np.abs(o['median']-o.key.map(tk)); print('overlap',len(o),dv.mean(),dv.median())
X_.to_pickle(C+'/EXTF.pkl'); feat(X_.key.tolist()).to_pickle(C+'/XEXT.pkl')

# ---- labels contradicted by Materials Project gaps, or flagged by the rule
m=pd.read_csv(B+'matbench/mp_gap.csv',keep_default_na=False); m.columns=['formula','g']; m['key']=m.formula.map(key); m=m.dropna(); M=m.groupby('key').g.agg(['min','median','max','size'])
cls=pd.read_pickle(C+"/gapcls.pkl"); cls=dict(zip(cls.key,cls.cls)); g=A[(A.task==0)&(A.y==0)].merge(M,left_on="key",right_index=True,how="left")
flag=set(g.key[g.key.map(cls).isin(["closed shell","open shell, balanced"])]); con=set(g.key[g["min"]>.1])
print("flagged",len(flag),"contradicted",len(con),"either",len(flag|con)); pd.Series(sorted(flag|con)).to_pickle(C+"/drop2.pkl"); pd.Series(sorted(con)).to_pickle(C+"/con43.pkl")
