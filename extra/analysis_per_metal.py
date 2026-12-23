import sys;sys.path.insert(0,'.')
from common import *
from scipy.stats import spearmanr
O=pd.read_pickle('results/e2_lomo_oof.pkl');y=O.y.values;rows=[]
for m,g in O.groupby('metal'):
    r=g.y-g.HGB
    rows.append(dict(metal=m,group=g.group.iloc[0],n=len(g),test_sd=g.y.std(),test_mean=g.y.mean(),bias=r.mean(),resid_sd=r.std(),MAE=r.abs().mean(),R2=1-(r**2).sum()/((g.y-g.y.mean())**2).sum()))
D=pd.DataFrame(rows)
# metal-level similarity: distance of held-out metal's descriptors to nearest other metal (Z, group, period, EN, rcov) and to training-set HOMO mean offset
tab=Fn.groupby('metal')[['m_group','m_period','m_EN','m_rcov','m_Z']].first()
Zs=(tab-tab.mean())/tab.std()
nn=[]
for m in D.metal:
    d=np.linalg.norm(Zs.drop(m).values-Zs.loc[m].values,axis=1);nn.append(d.min())
D['nn_dist']=nn
# offset of metal mean HOMO from mean of rest
rest=[Fn.HOMO_eV[Fn.metal!=m].mean() for m in D.metal];D['mean_offset']=D.test_mean-np.array(rest)
D['frac_bias']=D.bias.abs()/D.MAE
D['MAE_over_sd']=D.MAE/D.test_sd
D.to_csv('results/e4_per_metal.csv',index=False)
print(D.round(3).to_string())
for c in ['nn_dist','mean_offset','test_sd','m_period']:
    x=D[c] if c in D else D.metal.map(tab.m_period)
    print(c,'vs MAE spearman',spearmanr(np.abs(x),D.MAE))
print('period 6 vs rest MAE',D[D.group>0].assign(p=D.metal.map(tab.m_period)).groupby('p').MAE.median())
print('group12',D[D.group==12][['metal','test_sd','MAE','bias','R2']])
print('pooled group12 SD', Fn[Fn.m_group==12].HOMO_eV.std(), 'other groups SD',Fn[Fn.m_group!=12].groupby('m_group').HOMO_eV.std().round(2).to_dict())
