import numpy as np,pandas as pd,warnings;warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor as RF, ExtraTreesRegressor as ET
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, GroupKFold
F=pd.read_pickle(__import__('os').environ.get('TMQM_DIR','tmqm_data')+'/features.pkl')
DROP=["CSD_code","metal","donor_set","HOMO_eV","LUMO_eV","gap_eV","era"]
Fn=F[F.charge==0].reset_index(drop=True); Xn=Fn.drop(columns=DROP)
def metrics(y,p):
    r=y-p;return dict(MAE=np.abs(r).mean(),RMSE=np.sqrt((r**2).mean()),R2=1-(r**2).sum()/((y-y.mean())**2).sum(),rho=spearmanr(y,p)[0])
def hgb(seed=0): return HGB(max_iter=300,learning_rate=0.1,max_leaf_nodes=63,l2_regularization=1.0,random_state=seed)
def rf(seed=0): return make_pipeline(SimpleImputer(),RF(n_estimators=100,max_samples=0.3,min_samples_leaf=2,n_jobs=1,random_state=seed))
