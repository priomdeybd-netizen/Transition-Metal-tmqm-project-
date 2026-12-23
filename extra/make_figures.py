import sys;sys.path.insert(0,'.')
from common import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
C={'blue':'#2b6cb0','orange':'#dd6b20','grey':'#718096','red':'#c53030','green':'#2f855a'}
T=pd.concat([pd.read_csv(f'results/t1_{t}.csv') for t in ['HOMO_eV','LUMO_eV','gap_eV']])
S=['random 5-fold','new donor set','newer structures','unseen metal']
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
w=0.25
for i,t in enumerate(['HOMO_eV','LUMO_eV','gap_eV']):
    d=T[T.target==t].set_index('scheme').loc[S]
    ax[0].bar(np.arange(4)+(i-1)*w,d.MAE,w,label=t.split('_')[0].replace('gap','gap'),color=[C['blue'],C['orange'],C['green']][i])
    ax[1].bar(np.arange(4)+(i-1)*w,d.R2,w,color=[C['blue'],C['orange'],C['green']][i])
for a,l in zip(ax,['MAE (eV)','R²']):a.set_xticks(range(4));a.set_xticklabels(['random\n5-fold','new donor\nset','newer\nstructures','unseen\nmetal']);a.set_ylabel(l)
ax[0].legend(frameon=False);plt.tight_layout();plt.savefig('results/figures/fig1.png');plt.close()
# fig2 per-metal
R=pd.read_csv('results/e5_permetal_ratio.csv',index_col=0).sort_values('ratio')
fig,ax=plt.subplots(figsize=(7.2,3));x=np.arange(len(R))
ax.bar(x-0.2,R.random,0.4,label='random 5-fold',color=C['grey']);ax.bar(x+0.2,R.lomo,0.4,label='metal held out',color=C['red'])
ax.set_xticks(x);ax.set_xticklabels(R.index,rotation=90);ax.set_ylabel('HOMO MAE (eV), neutral');ax.legend(frameon=False);plt.tight_layout();plt.savefig('results/figures/fig2.png');plt.close()
# fig3 conformal
Cf=pd.read_csv('results/e5_conformal.csv');fig,ax=plt.subplots(figsize=(4.6,3));x=np.arange(4)
ax.bar(x-0.2,Cf.cov_random,0.4,label='random calibration',color=C['grey']);ax.bar(x+0.2,Cf.cov_group,0.4,yerr=Cf.cov_group_sd,label='group-aware calibration',color=C['blue'],capsize=2)
ax.axhline(0.9,color='k',lw=0.8,ls='--');ax.set_ylim(0.6,1);ax.set_xticks(x);ax.set_xticklabels(['random','donor set','unseen metal','newer'],fontsize=8);ax.set_ylabel('empirical coverage (nominal 0.90)');ax.legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=2);plt.tight_layout();plt.savefig('results/figures/fig3.png');plt.close()
# fig4/5 enrichment + parity
M19=['Ti','Zr','Hf','Ta','Mo','W','Co','Ni','Cu','Ru','Zn','Mn','Fe','Cr','V','Nb','Ir','Pt','Pd']
o=np.where(Fn.era=="1965-2020")[0];n=np.where((Fn.era=="2020-2024")&Fn.metal.isin(M19))[0];N=len(n);yt=Fn.HOMO_eV.values
hg=hgb(0).fit(Xn.iloc[o],yt[o]).predict(Xn.iloc[n]);pr=make_pipeline(SimpleImputer(),StandardScaler(),RidgeCV(alphas=np.logspace(-2,3,12))).fit(Xn.iloc[o],yt[o]).predict(Xn.iloc[n])
mm=Fn.iloc[o].groupby('metal').HOMO_eV.mean();mmp=Fn.metal.iloc[n].map(mm).values+1e-9*np.random.default_rng(0).normal(size=N);rr=np.random.default_rng(0).normal(size=N)
ks=np.unique(np.round(np.geomspace(0.003,0.2,25)*N).astype(int));fig,ax=plt.subplots(figsize=(4.6,3))
for nm,sc,c in [('HGB',hg,C['blue']),('ridge',pr,C['orange']),('metal mean',mmp,C['green']),('random',rr,C['grey'])]:
    ef=[];Tr=np.argsort(-yt[n])
    for k in ks:
        ef.append((len(set(Tr[:k])&set(np.argsort(-sc)[:k]))/k)/(k/N))
    ax.plot(ks/N*100,ef,label=nm,color=c)
ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('top k (% of pool)');ax.set_ylabel('enrichment factor');ax.legend(frameon=False);plt.tight_layout();plt.savefig('results/figures/fig4.png');plt.close()
fig,ax=plt.subplots(figsize=(3.8,3.6));ax.scatter(yt[n],hg,s=2,alpha=0.25,color=C['blue'],rasterized=True);lo,hi=yt[n].min(),yt[n].max();ax.plot([lo,hi],[lo,hi],'k',lw=0.8)
ax.set_xlabel('DFT HOMO (eV)');ax.set_ylabel('predicted HOMO (eV)');ax.set_xlim(-8.5,-1.5);ax.set_ylim(-8.5,-1.5);plt.tight_layout();plt.savefig('results/figures/fig5.png');plt.close()
# fig6 group-out
G=pd.read_csv('results/e5_group_out.csv');fig,ax=plt.subplots(figsize=(4.8,3))
ax.bar(G.group.astype(str),G.MAE,color=[C['red'] if g==12 else C['blue'] for g in G.group]);ax.set_xlabel('periodic group held out');ax.set_ylabel('HOMO MAE (eV)')
for i,r in G.iterrows():ax.text(i,r.MAE+0.02,f"R²={r.R2:.2f}",ha='center',fontsize=6)
plt.tight_layout();plt.savefig('results/figures/fig6.png');plt.close()
# fig7 fewshot
b=pd.read_csv('results/e3_fewshot.csv');b=b[b.draw<4];p=b.pivot_table(index=['draw','metal'],columns='k',values='MAE');pm=p.groupby('metal').mean()
fig,ax=plt.subplots(figsize=(4.6,3));ks=[0,25,100,500]
q=pm.quantile([.25,.5,.75]);ax.plot(range(4),q.loc[.5],'o-',color=C['blue']);ax.fill_between(range(4),q.loc[.25],q.loc[.75],alpha=0.2,color=C['blue'])
ax.set_xticks(range(4));ax.set_xticklabels(ks);ax.set_xlabel('complexes of the new metal added (k)');ax.set_ylabel('HOMO MAE (eV)');plt.tight_layout();plt.savefig('results/figures/fig7.png');plt.close()
print('ok')
