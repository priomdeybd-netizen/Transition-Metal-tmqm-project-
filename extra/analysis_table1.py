import sys;sys.path.insert(0,'.')
from common import *
tg=sys.argv[1:]
rng=np.random.default_rng(0)
for target in tg:
    y=Fn[target].values;sch={}
    sch['random 5-fold']=list(KFold(5,shuffle=True,random_state=0).split(Xn))
    sch['new donor set']=list(GroupKFold(5).split(Xn,groups=Fn.donor_set))
    sch['unseen metal']=list(GroupKFold(30).split(Xn,groups=Fn.metal))
    o=np.where(Fn.era=="1965-2020")[0];n=np.where(Fn.era=="2020-2024")[0];sch['newer structures']=[(o,n)]
    rows=[];oofs={}
    for s,folds in sch.items():
        oof=np.full(len(y),np.nan)
        for tr,te in folds: oof[te]=hgb(0).fit(Xn.iloc[tr],y[tr]).predict(Xn.iloc[te])
        ok=np.where(~np.isnan(oof))[0];m=metrics(y[ok],oof[ok]);oofs[s]=oof
        rows.append(dict(target=target,scheme=s,n=len(ok),**m));print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(f'results/t1_{target}.csv',index=False);pd.DataFrame(oofs).assign(metal=Fn.metal,y=y).to_pickle(f'results/t1oof_{target}.pkl')
