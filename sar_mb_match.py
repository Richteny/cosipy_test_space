import pandas as pd
B = "/data/scratch/richteny/thesis/cosipy_test_space/Dongkemadi_LHS-wide"
M = pd.read_csv(f"{B}_info_metrics.csv", index_col=0)
MB_SIG = 0.133
mb_ok = M.mb.abs() <= 3 * MB_SIG
print("MB-ok runs:", mb_ok.sum())
for tol in (15, 30, 45):
    sar_ok = (M.sar_meltdays_bias_desc.abs() <= tol) & (M.sar_meltdays_bias_asc.abs() <= tol)
    print(f"melt days within ±{tol} d (both passes): {sar_ok.sum()} runs, of which MB-ok: {(sar_ok & mb_ok).sum()}")

both = mb_ok & (M.sar_meltdays_bias_desc.abs() <= 30) & (M.sar_meltdays_bias_asc.abs() <= 30)
pd.set_option("display.width", 200)
print(M.loc[both, ["mb", "sar_meltdays_bias_desc", "sar_meltdays_bias_asc", "sar_onset_bias_desc",
                   "alb_rmse", "alb_MAM_bias"]].round(2).sort_values("alb_rmse").to_string())

D = pd.read_csv(f"{B}_filled_params.csv", index_col=0)
P = ["rrr_factor_summer", "rrr_factor_winter", "bias_T2_summer", "bias_T2_winter", "bias_LWin_summer",
     "bias_LWin_winter", "ws_factor", "alb_snow", "alb_firn", "albedo_depth", "t_wet", "t_star_K",
     "precip_lapse_rate", "precip_peak_elevation"]
D = D.loc[M.index, P]
print(pd.concat({"all": D.median(), "MB-ok": D[mb_ok].median(), "MB+SAR": D[both].median(),
                 "min MB+SAR": D[both].min(), "max MB+SAR": D[both].max()}, axis=1).round(3).to_string())
