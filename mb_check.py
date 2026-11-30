"""How many runs of the wide LHS hit the geodetic mass balance, and which parameters set the MB?
Reads the filled_params CSV of create_summary_lhs_alloutputs.py. Fill in MB_OBS / MB_SIG (B_05: Hugonnet et al.
2021 for the same glacier and period as the summary, 2000-2019).
"""
import numpy as np
import pandas as pd

CSV = "/data/scratch/richteny/thesis/cosipy_test_space/Dongkemadi_LHS-wide_filled_params.csv"
MB_OBS, MB_SIG = -0.493, 0.133          # m w.e. a-1, e.g. from B_05 -- fill in
K = (1, 2, 3, 4)                     # windows: |MB - MB_OBS| <= k sigma
PARAMS = ["rrr_factor_summer", "rrr_factor_winter", "bias_T2_summer", "bias_T2_winter", "bias_LWin_summer",
          "bias_LWin_winter", "ws_factor", "alb_snow", "alb_firn", "albedo_depth", "t_wet", "t_star_K",
          "precip_lapse_rate", "precip_peak_elevation"]

D = pd.read_csv(CSV, index_col=0)
D = D[D.mb.notna()]
print(f"{len(D)} runs with MB; MB min {D.mb.min():.2f}, 5/50/95 % {np.percentile(D.mb, [5, 50, 95]).round(2)}, "
      f"max {D.mb.max():.2f}")
print(pd.cut(D.mb, [-np.inf, -5, -3, -2, -1, -0.5, 0, 0.5, 1, np.inf]).value_counts().sort_index().to_string())
if MB_OBS is not None:
    for k in K:
        n = int((np.abs(D.mb - MB_OBS) <= k * MB_SIG).sum())
        print(f"within {k} sigma of {MB_OBS}: {n} runs ({100 * n / len(D):.1f} %)")
# which parameters set the MB (rank correlation over all runs)
P = [p for p in PARAMS if p in D]
print("\nSpearman rank correlation with MB:")
print(D[P + ["mb"]].corr(method="spearman")["mb"].drop("mb").sort_values(key=np.abs, ascending=False).round(2)
      .to_string())
if MB_OBS is not None:
    ok = np.abs(D.mb - MB_OBS) <= 2 * MB_SIG
    if ok.sum() >= 5:
        print("\nParameters of the runs within 2 sigma vs all runs (median [5-95 %]):")
        for p in P:
            a, b = D[p], D.loc[ok, p]
            print(f"{p:22s} all {a.median():9.4g} [{a.quantile(.05):.4g}-{a.quantile(.95):.4g}]   "
                  f"MB-ok {b.median():9.4g} [{b.quantile(.05):.4g}-{b.quantile(.95):.4g}]")
