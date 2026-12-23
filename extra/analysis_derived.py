import sys;sys.path.insert(0,'.')
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import json
out={}
H=pd.read_pickle('results/t1oof_HOMO_eV.pkl');y=H.y.values;metal=H.metal.values
# --- per-metal neutral ratio
mae=lambda col:pd.Series(np.abs(y-H[col].values)).groupby(metal).mean()
R=pd.DataFrame({'random':mae('random 5-fold'),'donor':mae('new donor set'),'lomo':mae('unseen metal')});R['ratio']=R.lomo/R.random
R['n']=pd.Series(metal).value_counts();R.to_csv('results/e5_permetal_ratio.csv')
out['ratio_median']=float(R.ratio.median());rng=np.random.default_rng(0)
bs=[R.ratio.values[rng.integers(0,30,30)] for _ in range(2000)];out['ratio_ci']=[float(np.percentile([np.median(b) for b in bs],2.5)),float(np.percentile([np.median(b) for b in bs],97.5))]
out['ratio_gt15']=R.index[R.ratio>1.5].tolist();out['ratio_lt12']=R.index[R.ratio<1.2].tolist()
print(R.round(3).sort_values('ratio').to_string());print(out)
# --- bootstrap CIs
ci={}
for s in ['random 5-fold','new donor set','unseen metal','newer structures']:
    oof=H[s].values;ok=np.where(~np.isnan(oof))[0];b=[]
    if s=='unseen metal':
        g={m:ok[metal[ok]==m] for m in np.unique(metal[ok])};ks=list(g)
        for _ in range(500):
            ii=np.concatenate([g[k] for k in rng.choice(ks,len(ks))]);r=metrics(y[ii],oof[ii]);b.append((r['MAE'],r['R2']))
    else:
        for _ in range(500):
            ii=rng.choice(ok,len(ok));r=metrics(y[ii],oof[ii]);b.append((r['MAE'],r['R2']))
    b=np.array(b);ci[s]=dict(MAE=np.percentile(b[:,0],[2.5,97.5]).tolist(),R2=np.percentile(b[:,1],[2.5,97.5]).tolist())
out['ci']=ci;print(ci)
# --- leave-periodic-group-out
rows=[]
for gr in sorted(Fn.m_group.unique()):
    te=(Fn.m_group==gr).values;p=hgb(0).fit(Xn[~te],y[~te]).predict(Xn[te]);r=metrics(y[te],p)
    rows.append(dict(group=int(gr),metals=' '.join(sorted(Fn.metal[te].unique())),n=int(te.sum()),test_sd=float(y[te].std()),bias=float((y[te]-p).mean()),**r));print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('results/e5_group_out.csv',index=False)
# --- conformal (protocol: see manuscript 2.5)
def q90(res,a=0.1):
    n=len(res);k=int(np.ceil((n+1)*(1-a)));return np.sort(res)[min(k,n)-1]
res_rand=np.abs(y-H['random 5-fold'].values)
conf=[]
for s,key in [('Random 5-fold','random 5-fold'),('New donor set','new donor set'),('Unseen metal','unseen metal'),('Newer structures','newer structures')]:
    oof=H[key].values;ok=np.where(~np.isnan(oof))[0];res=np.abs(y-oof);cr,wr,cg,wg=[],[],[],[]
    grp=Fn.donor_set.values if key=='new donor set' else (metal if key=='unseen metal' else None)
    for rep in range(30):
        r2=np.random.default_rng(rep)
        if grp is None: perm=r2.permutation(ok);cal,te=perm[:len(ok)//2],perm[len(ok)//2:]
        else:
            u=np.unique(grp[ok]);cu=set(r2.choice(u,len(u)//2,replace=False));m=np.array([g in cu for g in grp[ok]]);cal,te=ok[m],ok[~m]
        # random calibration: residuals of random-5-fold predictions of a random half of all complexes
        calr=r2.choice(len(y),len(y)//2,replace=False);qr=q90(res_rand[calr]);qg=q90(res[cal])
        cr.append((res[te]<=qr).mean());wr.append(2*qr);cg.append((res[te]<=qg).mean());wg.append(2*qg)
    conf.append(dict(scenario=s,cov_random=np.mean(cr),w_random=np.mean(wr),cov_group=np.mean(cg),w_group=np.mean(wg),cov_group_sd=np.std(cg),cov_random_sd=np.std(cr)));print(conf[-1],flush=True)
pd.DataFrame(conf).to_csv('results/e5_conformal.csv',index=False)
# --- enrichment: train old, rank newer neutral of 19 metals
M19=['Ti','Zr','Hf','Ta','Mo','W','Co','Ni','Cu','Ru','Zn','Mn','Fe','Cr','V','Nb','Ir','Pt','Pd']
o=np.where(Fn.era=="1965-2020")[0];n=np.where((Fn.era=="2020-2024")&Fn.metal.isin(M19))[0];N=len(n);out['N_enrich']=int(N)
res_tab=[]
def enr(true,score,k,high=True):
    s=1 if high else -1;T=set(np.argsort(-s*true)[:k]);P=set(np.argsort(-s*score)[:k]);ov=len(T&P);return (ov/k)/(k/len(true)),ov/k
rowsE=[]
for tg,high in [('HOMO_eV',True),('LUMO_eV',False)]:
    yt=Fn[tg].values;hg=hgb(0).fit(Xn.iloc[o],yt[o]).predict(Xn.iloc[n])
    pr=make_pipeline(SimpleImputer(),StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,12))).fit(Xn.iloc[o],yt[o]).predict(Xn.iloc[n])
    mm=Fn.iloc[o].groupby('metal')[tg].mean();mmp=Fn.metal.iloc[n].map(mm).values
    rr=np.random.default_rng(0).normal(size=N)
    for frac in (0.01,0.05):
        k=int(round(frac*N));row=dict(target=tg,frac=frac,k=k)
        for nm,sc in [('HGB',hg),('Ridge',pr),('Metal mean',mmp+1e-9*rr),('Random',rr)]:
            e,rc=enr(yt[n],sc,k,high);row[nm]=e;row[nm+'_recall']=rc
        rowsE.append(row);print(row)
    if tg=='HOMO_eV':
        thr=np.percentile(yt[n],90);pos=yt[n]>=thr;sel=hg>=thr;res_new=np.abs(yt[o]*0)  # placeholder
        # interval rule: group-aware q from newer-structure oof residuals of the 18,306 newer complexes of OTHER half
        Hn=np.abs(yt[n]-hg);half=np.random.default_rng(1).permutation(N);cal,te=half[:N//2],half[N//2:]
        q=q90(Hn[cal]);lb=hg-q
        def pr_(m,mask):return dict(n=int(m.sum()),precision=float((m&mask).sum()/max(m.sum(),1)),recall=float((m&mask).sum()/max(mask.sum(),1)))
        out['screen']=dict(threshold=float(thr),positives=int(pos.sum()),N=int(N),point_all=pr_(sel,pos),interval_testhalf=pr_(lb[te]>=thr,pos[te]),point_testhalf=pr_(sel[te],pos[te]),q=float(q))
pd.DataFrame(rowsE).to_csv('results/e5_enrichment.csv',index=False)
# --- charge pooling
y2=F.HOMO_eV.values;X2=F.drop(columns=DROP);tr,te=next(KFold(5,shuffle=True,random_state=0).split(X2))
m=hgb(0).fit(X2.iloc[tr],y2[tr]);p=m.predict(X2.iloc[te]);out['pooled_HGB']=metrics(y2[te],p)
rd=make_pipeline(SimpleImputer(),StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,12))).fit(X2.iloc[tr],y2[tr]);out['pooled_ridge']=metrics(y2[te],rd.predict(X2.iloc[te]))
base=np.abs(y2[te]-p).mean();pi={}
for f in ['charge','m_group','m_Z','CN']:
    Xp=X2.iloc[te].copy();Xp[f]=np.random.default_rng(0).permutation(Xp[f].values);pi[f]=float(np.abs(y2[te]-m.predict(Xp)).mean()-base)
out['perm_importance_MAE_increase']=pi;out['pooled_fold0']=True
out['neutral_share']=float((F.charge==0).mean())
json.dump(out,open('results/e5_summary.json','w'),indent=1,default=float);print(json.dumps(out,indent=1,default=float))
