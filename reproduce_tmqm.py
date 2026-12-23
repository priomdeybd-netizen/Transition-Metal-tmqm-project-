#!/usr/bin/env python3
"""Reproduces the analyses of: Dey, Talukder, Roy - How far can machine learning be trusted for
transition-metal-complex frontier-orbital energies? (tmQM, geometry-only features).
Usage:  python reproduce_tmqm.py [stage]      stage in: features | splits | lomo | fewshot | diagnostics | all
Requires: numpy, pandas, scipy, scikit-learn.  Data are downloaded from the tmQM repository (MIT licence).
Set OMP_NUM_THREADS=1 on small machines (oversubscription made runs >30x slower in our tests).
"""
import os, sys, re, gzip, time, urllib.request, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestRegressor as RF
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore")
D = os.environ.get("TMQM_DIR", "tmqm_data"); OUT = os.environ.get("TMQM_OUT", "results")
os.makedirs(D, exist_ok=True); os.makedirs(OUT, exist_ok=True)
BASE = "https://raw.githubusercontent.com/uiocompcat/tmQM/master/tmQM/"
FILES = ["tmQM_X1.xyz.gz", "tmQM_X2.xyz.gz", "tmQM_X3.xyz.gz", "tmQM_y.csv"]
import gzip,re,numpy as np
METALS = ["Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","La","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg"]
GROUP  = dict(zip(METALS, [3,4,5,6,7,8,9,10,11,12, 3,4,5,6,7,8,9,10,11,12, 3,4,5,6,7,8,9,10,11,12]))
PERIOD = dict(zip(METALS, [4]*10 + [5]*10 + [6]*10))
ZNUM   = dict(zip(METALS, [21,22,23,24,25,26,27,28,29,30, 39,40,41,42,43,44,45,46,47,48, 57,72,73,74,75,76,77,78,79,80]))
EN_M   = dict(zip(METALS, [1.36,1.54,1.63,1.66,1.55,1.83,1.88,1.91,1.90,1.65, 1.22,1.33,1.6,2.16,1.9,2.2,2.28,2.20,1.93,1.69, 1.10,1.3,1.5,2.36,1.9,2.2,2.20,2.28,2.54,2.00]))
RCOV_M = dict(zip(METALS, [1.70,1.60,1.53,1.39,1.39,1.32,1.26,1.24,1.32,1.22, 1.90,1.75,1.64,1.54,1.47,1.46,1.42,1.39,1.45,1.44, 2.07,1.75,1.70,1.62,1.51,1.44,1.41,1.36,1.36,1.32]))
LIG = ["H","B","C","N","O","F","Si","P","S","Cl","As","Se","Br","I"]
RCOV_L = dict(zip(LIG, [0.31,0.84,0.76,0.71,0.66,0.57,1.11,1.07,1.05,1.02,1.19,1.20,1.20,1.39]))
EN_L   = dict(zip(LIG, [2.20,2.04,2.55,3.04,3.44,3.98,1.90,2.19,2.58,3.16,2.18,2.55,2.96,2.66]))
HA2EV = 27.211386245988
CUT = 1.15   # an atom counts as bonded to the metal if distance < CUT * (sum of covalent radii)

def read_xyz_gz(path):
    with gzip.open(path, "rt") as fh:
        while True:
            l = fh.readline()
            if not l: break
            if not l.strip(): continue
            n = int(l); h = fh.readline(); sym, xyz = [], np.empty((n, 3))
            for i in range(n):
                p = fh.readline().split(); sym.append(p[0]); xyz[i] = p[1:4]
            m = re.search(r"CSD_code = (\S+) \| q = (-?\d+) \| S = (\d+) \| Stoichiometry = (\S+) \| MND = (\d+)", h)
            yield dict(CSD_code=m.group(1), q=int(m.group(2)), MND=int(m.group(5))), sym, xyz

def featurize(hdr, sym, xyz):
    sym = np.array(sym); mi = [i for i, s in enumerate(sym) if s in GROUP]
    assert len(mi) == 1, hdr["CSD_code"]              # tmQM complexes are mononuclear
    mi = mi[0]; M = str(sym[mi]); d = np.linalg.norm(xyz - xyz[mi], axis=1)
    others = np.arange(len(sym)) != mi
    rl = np.array([RCOV_L.get(s, 0.0) for s in sym]); bonded = others & (d < CUT * (RCOV_M[M] + rl))
    heavy = bonded & (sym != "H")
    f = dict(CSD_code=hdr["CSD_code"], metal=M, charge=hdr["q"], MND=hdr["MND"], m_group=GROUP[M], m_period=PERIOD[M],
             m_Z=ZNUM[M], m_EN=EN_M[M], m_rcov=RCOV_M[M], n_atoms=len(sym))
    for e in LIG: f["n_" + e] = int((sym == e).sum())
    f["CN"] = int(bonded.sum()); f["CN_heavy"] = int(heavy.sum())
    for e in LIG: f["don_" + e] = int((bonded & (sym == e)).sum())
    if heavy.any():
        dn = d[heavy]; rel = dn / (RCOV_M[M] + rl[heavy])
        f.update(d_mean=dn.mean(), d_min=dn.min(), d_max=dn.max(), rel_mean=rel.mean(), rel_min=rel.min(), rel_max=rel.max(),
                 donor_EN_mean=float(np.mean([EN_L[s] for s in sym[heavy]])))
    else:
        f.update(d_mean=np.nan, d_min=np.nan, d_max=np.nan, rel_mean=np.nan, rel_min=np.nan, rel_max=np.nan, donor_EN_mean=np.nan)
    f["Rg"] = float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean())); f["r_max_from_M"] = float(d.max()); f["frac_H"] = f["n_H"] / len(sym)
    f["donor_set"] = "".join(f"{e}{int((bonded & (sym == e)).sum())}" for e in LIG if e != "H" and (bonded & (sym == e)).sum() > 0) or "none"
    return f


DROP = ["CSD_code","metal","donor_set","HOMO_eV","LUMO_eV","gap_eV","era"]
def metrics(y, p):
    r = y - p
    return dict(MAE=np.abs(r).mean(), RMSE=np.sqrt((r**2).mean()), R2=1-(r**2).sum()/((y-y.mean())**2).sum(), rho=spearmanr(y, p)[0])
def hgb(seed=0): return HGB(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, l2_regularization=1.0, random_state=seed)
def rf(seed=0): return make_pipeline(SimpleImputer(), RF(n_estimators=100, max_samples=0.3, min_samples_leaf=2, n_jobs=1, random_state=seed))

def stage_features():
    for f in FILES:
        p = os.path.join(D, f)
        if not os.path.exists(p): print("downloading", f); urllib.request.urlretrieve(BASE + f, p)
    rows = [featurize(h, s, x) for fn in FILES[:3] for h, s, x in read_xyz_gz(os.path.join(D, fn))]
    F = pd.DataFrame(rows); y = pd.read_csv(os.path.join(D, "tmQM_y.csv"), sep=";")
    assert len(F) == len(y) and (F.CSD_code.values == y.CSD_code.values).all()
    F["HOMO_eV"] = y.HOMO_Energy.values*HA2EV; F["LUMO_eV"] = y.LUMO_Energy.values*HA2EV; F["gap_eV"] = y.HL_Gap.values*HA2EV; F["era"] = y.CSD_years.values
    F.to_pickle(os.path.join(D, "features.pkl")); print(F.shape)
def load():
    F = pd.read_pickle(os.path.join(D, "features.pkl")); Fn = F[F.charge == 0].reset_index(drop=True); return F, Fn, Fn.drop(columns=DROP)

def stage_splits(target="HOMO_eV", seeds=5):
    F, Fn, Xn = load(); y = Fn[target].values; rows = []
    for s in range(seeds):
        oof = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=s).split(Xn): oof[te] = hgb(s).fit(Xn.iloc[tr], y[tr]).predict(Xn.iloc[te])
        rows.append(dict(scheme="random 5-fold", seed=s, **metrics(y, oof)))
        ds = Fn.donor_set.values; u = np.unique(ds); perm = np.random.default_rng(100+s).permutation(len(u))
        fold_of = dict(zip(u[perm], np.arange(len(u)) % 5)); f = np.array([fold_of[d] for d in ds]); oof = np.zeros(len(y))
        for k in range(5): te = f == k; oof[te] = hgb(s).fit(Xn[~te], y[~te]).predict(Xn[te])
        rows.append(dict(scheme="new donor set", seed=s, **metrics(y, oof)))
    o = np.where(Fn.era == "1965-2020")[0]; n = np.where(Fn.era == "2020-2024")[0]
    rows.append(dict(scheme="older->newer (drift control)", seed=0, **metrics(y[n], hgb().fit(Xn.iloc[o], y[o]).predict(Xn.iloc[n]))))
    pd.DataFrame(rows).to_csv(f"{OUT}/splits_{target}.csv", index=False); print(pd.DataFrame(rows).groupby("scheme")[["MAE","R2","rho"]].agg(["mean","std"]).round(3))

def stage_lomo(target="HOMO_eV"):
    F, Fn, Xn = load(); y = Fn[target].values; oofs = {}
    for name, mk in [("HGB", hgb), ("RF", rf)]:
        oof = np.zeros(len(y))
        for m in sorted(Fn.metal.unique()): te = (Fn.metal == m).values; oof[te] = mk().fit(Xn[~te], y[~te]).predict(Xn[te])
        oofs[name] = oof; print(name, metrics(y, oof))
    pd.DataFrame(oofs).assign(metal=Fn.metal, y=y, group=Fn.m_group).to_pickle(f"{OUT}/lomo_oof_{target}.pkl")

def stage_fewshot(target="HOMO_eV", draws=4, KS=(0, 25, 100, 500), w=10.0):
    F, Fn, Xn = load(); y = Fn[target].values; rows = []
    mk = lambda: HGB(max_iter=150, learning_rate=0.12, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
    for d in range(draws):
        rng = np.random.default_rng(1000+d)
        for M in sorted(Fn.metal.unique()):
            idx = rng.permutation(np.where(Fn.metal == M)[0]); npool = min(max(KS), len(idx)//2); pool, te = idx[:npool], idx[npool:]; other = np.where(Fn.metal != M)[0]
            for k in KS:
                if k > len(pool): continue
                tr = np.concatenate([other, pool[:k]]); sw = np.concatenate([np.ones(len(other)), np.full(k, w)])
                rows.append(dict(draw=d, metal=M, k=k, n_test=len(te), **metrics(y[te], mk().fit(Xn.iloc[tr], y[tr], sample_weight=sw).predict(Xn.iloc[te]))))
        pd.DataFrame(rows).to_csv(f"{OUT}/fewshot_{target}.csv", index=False)

def stage_diagnostics(target="HOMO_eV"):
    F, Fn, Xn = load(); O = pd.read_pickle(f"{OUT}/lomo_oof_{target}.pkl"); rows = []
    for m, g in O.groupby("metal"):
        r = g.y - g.HGB; rows.append(dict(metal=m, group=g.group.iloc[0], n=len(g), test_sd=g.y.std(), bias=r.mean(), resid_sd=r.std(), MAE=r.abs().mean(), R2=1-(r**2).sum()/((g.y-g.y.mean())**2).sum()))
    P = pd.DataFrame(rows); P["mean_offset"] = [Fn[target][Fn.metal == m].mean()-Fn[target][Fn.metal != m].mean() for m in P.metal]
    P.to_csv(f"{OUT}/per_metal_{target}.csv", index=False); print(P.round(3).to_string())

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("features", stage_features), ("splits", stage_splits), ("lomo", stage_lomo), ("fewshot", stage_fewshot), ("diagnostics", stage_diagnostics)]:
        if st in (name, "all"): t = time.time(); fn(); print(name, f"{time.time()-t:.0f}s")
