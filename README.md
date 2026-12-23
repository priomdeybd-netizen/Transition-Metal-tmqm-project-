# tmQM validation study - analysis code

Reproduces Tables 1-4 and Figs 1-7 of: Dey, Talukder, Roy, "How far can machine learning be trusted for
transition-metal-complex frontier-orbital energies?" (tmQM, geometry-only features).

    pip install numpy pandas scipy scikit-learn
    export OMP_NUM_THREADS=1      # important on 2-4 core machines
    python reproduce_tmqm.py features      # downloads tmQM (MIT licence), builds 55 geometry features (~40 s)
    python reproduce_tmqm.py splits        # random / donor-set (5 seeds) / older->newer
    python reproduce_tmqm.py lomo          # leave-one-metal-out, HGB and random forest (~35 min on 2 cores)
    python reproduce_tmqm.py fewshot       # 4 random draws (~1 h on 2 cores)
    python reproduce_tmqm.py diagnostics   # per-metal bias / spread

Tested with Python 3.13, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1.
The folder `results/` holds the outputs used in the manuscript (t1_* = Table 1, e5_* = per-metal ratios, conformal,
group hold-out, enrichment; e1 = repeated splits; e3 = few-shot draws; e4 = per-metal diagnostics).
Derived analyses (run from this folder after `features`, with `PYTHONPATH=extra`; scripts read/write ./results):

    python extra/analysis_table1.py HOMO_eV LUMO_eV gap_eV   # Table 1 and out-of-fold predictions
    python extra/analysis_derived.py                         # per-metal ratios, bootstrap, group hold-out, conformal, enrichment, charge pooling
    python extra/analysis_per_metal.py                       # bias vs scatter (needs results/e2_lomo_oof.pkl from `reproduce_tmqm.py lomo`)
    python extra/make_figures.py                             # Figs 1-7

(`results/e2_lomo_oof.pkl` is the saved leave-one-metal-out output used here; `lomo` rewrites it as `lomo_oof_HOMO_eV.pkl`.)
