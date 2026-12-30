"""Step 1. Curate both datasets and compute the descriptors. Writes A.pkl, X.pkl, DP.pkl and gapcls.pkl."""
import os
C=os.environ["CC"]   # work folder, see README
import glob,itertools,shutil,time,warnings,numpy as np,pandas as pd,matminer
warnings.filterwarnings("ignore"); D=os.environ.get("DATA","data"); os.makedirs(C,exist_ok=True)
shutil.copy(D+"/Supercon/Supercon_data.csv",C+"/sc.csv"); shutil.copy(D+"/CrabNet/data/matbench/expt_gap.csv",C+"/gap.csv")
from pymatgen.core import Composition
g=pd.read_csv(C+"/gap.csv"); s=pd.read_csv(C+"/sc.csv")
print(g.head(3),g.shape); print(s.shape,(s.Tc==0).sum(),s.Tc.describe())
g.columns=["formula","y"]; s.columns=["formula","y"]
def key(f):
    try:
        c=Composition(f).fractional_composition
        d={str(e):round(v,4) for e,v in c.get_el_amt_dict().items() if v>1e-6}
        if any(k in("D","T") for k in d) or len(d)==0: return None
        return "|".join(f"{k}:{d[k]}" for k in sorted(d))
    except Exception: return None
log={}
for n,df in(("gap",g),("tc",s)):
    log[n]={"raw":len(df)}
    df["key"]=df.formula.map(key); log[n]["unparsed"]=int(df.key.isna().sum()); df.dropna(subset=["key"],inplace=True)
log["tc"]["zero"]=int((s.y<=0).sum()); s=s[s.y>0]
def dd(df,tol,rel):
    a=df.groupby("key").y.agg(["median","min","max","size"]); f=df.groupby("key").formula.first()
    sp=(a["max"]-a["min"]); bad=sp>(np.maximum(tol,rel*a["median"]))
    r=a[~bad]; return pd.DataFrame({"formula":f[r.index],"y":r["median"]}).reset_index(),int(bad.sum()),int((a["size"]>1).sum())
G,b1,m1=dd(g,0.2,0); S,b2,m2=dd(s,2.0,0.2)
log["gap"].update(conflict=b1,multi=m1,final=len(G)); log["tc"].update(conflict=b2,multi=m2,final=len(S)); print(log)
sysf=lambda k:"-".join(x.split(":")[0] for x in k.split("|"))
G["sys"]=G.key.map(sysf); S["sys"]=S.key.map(sysf)
print("systems",G.sys.nunique(),S.sys.nunique(),"shared systems",len(set(G.sys)&set(S.sys)),"shared comps",len(set(G.key)&set(S.key)))
m=G.merge(S,on="key"); print(m[["formula_x","y_x","y_y"]].sort_values("y_x").tail(12)); print("shared zero gap",(m.y_x==0).sum(),len(m))
print("gap zero",(G.y==0).sum(),G.y.describe()); print(S.y.describe(),(S.y>77).sum(),(S.y>10).sum())
el=lambda D:set(e for k in D.sys for e in k.split("-")); print("elements",len(el(G)),len(el(S)),len(el(G)&el(S)))
A=pd.concat([G.assign(task=0),S.assign(task=1)],ignore_index=True)
base=os.path.dirname(matminer.__file__)
props=["Number","MendeleevNumber","AtomicWeight","MeltingT","Column","Row","CovalentRadius","Electronegativity","NsValence","NpValence","NdValence","NfValence","NValence","NsUnfilled","NpUnfilled","NdUnfilled","NfUnfilled","NUnfilled","GSvolume_pa","GSbandgap","GSmagmom","SpaceGroupNumber"]
from pymatgen.core import Element
def rd(p):
    v=[]
    for l in open(base+f"/utils/data_files/magpie_elementdata/{p}.table"):
        try: v.append(float(l.split()[0]))
        except Exception: v.append(np.nan)
    return np.array((v+[np.nan]*120)[:118])
P=np.stack([rd(p) for p in props],1)
P=np.where(np.isnan(P),np.nanmean(P,0),P)
keys=list(dict.fromkeys(A.key)); rows=[]
for k in keys:
    z=np.array([Element(x.split(":")[0]).Z-1 for x in k.split("|")]); f=np.array([float(x.split(":")[1]) for x in k.split("|")]); f=f/f.sum(); V=P[z]
    mean=f@V; ad=f@np.abs(V-mean); mn=V.min(0); mx=V.max(0); mode=V[f>=f.max()-1e-6].min(0)
    val=mean[8:12]; r=[mean,ad,mn,mx,mx-mn,mode,[len(f)]+[np.sum(f**p)**(1/p) for p in(2,3,5,7,10)],val/max(val.sum(),1e-9)]
    rows.append(np.concatenate(r))
cols=[f"{s_} {p}" for s_ in("mean","avg_dev","min","max","range","mode") for p in props]+["n_elements","2-norm","3-norm","5-norm","7-norm","10-norm"]+[f"frac {o} valence" for o in"spdf"]
X=pd.DataFrame(np.array(rows),columns=cols,index=keys); X=X.loc[:,X.nunique()>1]; print(X.shape,X.isna().sum().sum())
A.to_pickle(C+"/A.pkl"); X.to_pickle(C+"/X.pkl")

# ---- 15 charge-balance and stoichiometry descriptors
XD=X
from pymatgen.core import Element
TM=set("Ti V Cr Mn Fe Co Ni Cu Zr Nb Mo Tc Ru Rh Pd Ag Hf Ta W Re Os Ir Pt Au".split()); AN={"O":-2,"F":-1,"Cl":-1,"Br":-1,"I":-1,"S":-2,"Se":-2,"Te":-2,"N":-3,"P":-3,"As":-3,"Sb":-3}
OX={"H":1,"Li":1,"Na":1,"K":1,"Rb":1,"Cs":1,"Be":2,"Mg":2,"Ca":2,"Sr":2,"Ba":2,"Zn":2,"Cd":2,"Hg":2,"B":3,"Al":3,"Ga":3,"In":3,"Tl":3,"C":4,"Si":4,"Ge":4,"Sn":4,"Pb":2,"Bi":3,"Sc":3,"Y":3,"Ce":4,"Eu":3,"Yb":3,"Th":4,"U":4,"Ti":4,"V":5,"Cr":3,"Mn":2,"Fe":2,"Co":2,"Ni":2,"Cu":2,"Zr":4,"Nb":5,"Mo":6,"Ru":4,"Rh":3,"Pd":2,"Ag":1,"Hf":4,"Ta":5,"W":6,"Re":7,"Os":4,"Ir":4,"Pt":2,"Au":3}
def nom(e):
    if e in AN: return AN[e]
    if e in OX: return OX[e]
    return 3 if Element(e).is_lanthanoid or Element(e).is_actinoid else (Element(e).common_oxidation_states or (0,))[0]
def feats(k):
    d={p.split(":")[0]:float(p.split(":")[1]) for p in k.split("|")}; s=sum(d.values()); d={e:v/s for e,v in d.items()}; f=np.array(list(d.values()))
    z={e:nom(e) for e in d}; 
    # an anion-former counts as an anion only if a more electronegative anion is not the sole anion (Sb, As, Te in oxides are cations)
    if ("O" in d or "F" in d):
        for e,v in(("Sb",5),("As",5),("P",5),("S",6),("Se",4),("Te",4)):
            if e in d and d.get("O",0)+d.get("F",0)>d[e]*1.5 and not any(t in d for t in("Fe","Ni")): z[e]=v
    Q=sum(d[e]*z[e] for e in d); tm=[e for e in d if e in TM]; nt=sum(d[e] for e in tm); an=sum(d[e] for e in d if z[e]<0)
    rest=sum(d[e]*z[e] for e in d if e not in TM); imp=float(np.clip(-rest/nt,-4,8)) if nt>0 else 0.; tn=sum(d[e]*z[e] for e in tm)/nt if nt>0 else 0.
    ref=nt if nt>0 else f.max(); a=f/ref; fr=np.abs(a-np.round(a))
    # smallest multiplier that makes all amounts near-integers
    b=f/f.min(); mult=next((n for n in range(1,13) if np.all(np.abs(b*n-np.round(b*n))<.03*n)),13)
    nf=f[(f>0)]; 
    return dict(charge_imbalance=Q,abs_charge_imbalance=abs(Q),implied_metal_valence=imp,metal_valence_shift=(imp-tn if nt>0 and an>0 else 0.),carriers_per_metal=float(np.clip(Q/nt,-6,6)) if nt>0 else 0.,valence_frac_part=abs(imp-round(imp)) if nt>0 else 0.,anion_fraction=an,anion_per_metal=min(an/nt,12) if nt>0 else 0.,mean_noninteger=fr.mean(),max_noninteger=fr.max(),min_fraction=f.min(),minor_fraction=f[f<.05].sum(),n_minor=(f<.05).sum(),formula_multiplier=mult,mixing_entropy=float(-(nf*np.log(nf)).sum()))
DP=pd.DataFrame([feats(k) for k in XD.index],index=XD.index).astype(float); DP.to_pickle(C+"/DP.pkl"); print(DP.shape,DP.isna().sum().sum())

# ---- rule for doubtful zero band gaps
G=A[A.task==0].copy()
AN={"O":-2,"F":-1,"Cl":-1,"Br":-1,"I":-1}
CS={"H":[1],"Li":[1],"Na":[1],"K":[1],"Rb":[1],"Cs":[1],"Ag":[1],"Be":[2],"Mg":[2],"Ca":[2],"Sr":[2],"Ba":[2],"Zn":[2],"Cd":[2],"Hg":[2],"Pb":[2,4],"Sn":[2,4],"B":[3],"Al":[3],"Ga":[3],"In":[3],"Tl":[1,3],"Sc":[3],"Y":[3],"La":[3],"Lu":[3],"C":[4],"Si":[4],"Ge":[4],"Ti":[4],"Zr":[4],"Hf":[4],"N":[5],"P":[5],"As":[3,5],"Sb":[3,5],"Bi":[3],"V":[5],"Nb":[5],"Ta":[5],"S":[4,6],"Se":[4,6],"Te":[4,6],"Mo":[6],"W":[6],"Re":[7]}
OS={"Ti":[3],"V":[3,4],"Cr":[3],"Mn":[2,3,4],"Fe":[2,3],"Co":[2,3],"Ni":[2],"Cu":[2],"Ru":[4,5],"Rh":[3],"Pd":[2],"Ir":[4],"Os":[5],"Mo":[4,5],"Ce":[3,4],"Pr":[3],"Nd":[3],"Sm":[3],"Eu":[2,3],"Gd":[3],"Tb":[3],"Dy":[3],"Ho":[3],"Er":[3],"Tm":[3],"Yb":[3],"U":[4,6],"Th":[4]}
def cls(k):
    d={p.split(":")[0]:float(p.split(":")[1]) for p in k.split("|")}; an={e for e in d if e in AN}; cat=[e for e in d if e not in AN]
    if not an or not cat: return "no oxide/halide anion"
    q=sum(d[e]*AN[e] for e in an)
    def ok(T):
        o=[T(e) for e in cat]
        return all(o) and any(abs(q+sum(d[e]*z for e,z in zip(cat,c)))<.004 for c in itertools.product(*o))
    if ok(lambda e:CS.get(e,[])): return "closed shell"
    if ok(lambda e:CS.get(e,[])+OS.get(e,[])): return "open shell, balanced"
    return "not balanced"
G["cls"]=G.key.map(cls); 
G[["key","cls"]].to_pickle(C+"/gapcls.pkl"); print("done")
