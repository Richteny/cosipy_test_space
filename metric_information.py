"""
Which observations constrain which parameters -- and do they separate the summer from the winter precipitation
factor, or only their combination?  Round-1 wide LHS (Dongkemadi), as input for the wave-2 design.

Inputs
  * FILLED_CSV: create_summary_lhs_alloutputs.py (parameters, mb, alb1..N = modelled albedo at the obs dates)
  * ALB_OBS: the observed glacier-mean albedo (same file and period as the summary)
  * SAR_CSV (optional): sar_wsla.py, one row per run

Metrics per run (model - observation)
  mb                     mass balance 2000-2019 (m w.e. a-1)
  alb_<season>_bias      mean albedo bias in DJF / MAM / JJA / SON (scene dates in that season)
  alb_rmse               RMSE over all scenes
  alb_amp_bias           seasonal amplitude (JJA minus DJF mean) model - obs
  alb_jja_min_bias       mean over years of the lowest JJA albedo, model - obs
  sar_*                  from sar_wsla.py (altitude bias / RMSE, category agreement, onset and melt-day bias)

Three questions
  1. Sensitivity: rank correlation metric vs parameter over ALL runs (what each metric responds to).
  2. Beyond the MB: the same, but only among runs within MB_K sigma of the geodetic MB. A metric that still
     correlates there adds information the MB does not have.
  3. Summer vs winter: split = ln(rrr_factor_summer) - ln(rrr_factor_winter) (the share of the precipitation that
     falls in summer, at a given total). Among the MB-ok runs the two factors trade off; a metric that correlates
     with the split separates them.
  How strongly: among the MB-ok runs, keep the KEEP share with the smallest |metric| (one metric at a time, then
  all together by rank sum) and compare the 5-95 % width of each parameter with the MB-ok runs and with the prior
  (width ratio < 1 = narrower). Indicative only: about 50-100 runs; a wave-2 emulator will do this properly.

Outputs: {OUT}_metrics.csv (per run), {OUT}_spearman_all.csv / _mbok.csv, {OUT}_shrinkage.csv, two figures.
"""
import numpy as np
import pandas as pd
import xarray as xr

# ---------------- configuration -----------------------------------------------------------------------------
GLACIER = "Dongkemadi"
BASE = "/data/scratch/richteny/thesis/cosipy_test_space"
FILLED_CSV = f"{BASE}/{GLACIER}_LHS-wide_filled_params.csv"
ALB_OBS = f"/data/scratch/richteny/Ren_21_Albedo/{GLACIER}_hrz-merged_mean-albedos.nc"
ALB_OBS_VAR = None              # variable with the observed albedo; None = the first data variable with "alb" in it
SAR_CSV = f"{BASE}/{GLACIER}_LHS-wide_sar_runs.csv"   # None or missing file = no SAR metrics
OUT = f"{BASE}/{GLACIER}_LHS-wide_info"
MB_OBS, MB_SIG = -0.493, 0.133   # m w.e. a-1: fill in MB_SIG as in mb_check.py
MB_K = 3                        # MB-ok = |mb - MB_OBS| <= MB_K * MB_SIG
KEEP = 0.5                      # share of the MB-ok runs kept per metric for the width comparison
LOG = ["rrr_factor_summer", "rrr_factor_winter", "ws_factor"]
PARAMS = ["rrr_factor_summer", "rrr_factor_winter", "bias_T2_summer", "bias_T2_winter", "bias_LWin_summer",
          "bias_LWin_winter", "ws_factor", "alb_snow", "alb_firn", "albedo_depth", "t_wet", "t_star_K",
          "precip_lapse_rate", "precip_peak_elevation"]
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def obs_albedo():
    ds = xr.open_dataset(ALB_OBS).sortby("time").sel(time=slice("1990-01-01", "2023-12-31"))
    var = ALB_OBS_VAR or next(v for v in ds.data_vars if "alb" in v.lower())
    print(f"observed albedo: {ALB_OBS} [{var}], {ds.sizes['time']} scenes")
    return pd.Series(ds[var].values.astype(float), index=pd.DatetimeIndex(ds.time.values))


def albedo_metrics(D, obs):
    cols = [f"alb{i}" for i in range(1, len(obs) + 1) if f"alb{i}" in D]
    M = D[cols].to_numpy(float)
    o = obs.values[:len(cols)]
    t = obs.index[:len(cols)]
    E = M - o[None, :]
    out = {"alb_rmse": np.sqrt(np.nanmean(E ** 2, axis=1))}
    for s, mm in SEASONS.items():
        sel = t.month.isin(mm)
        out[f"alb_{s}_bias"] = np.nanmean(E[:, sel], axis=1)
    jja, djf = t.month.isin(SEASONS["JJA"]), t.month.isin(SEASONS["DJF"])
    out["alb_amp_bias"] = ((np.nanmean(M[:, jja], 1) - np.nanmean(M[:, djf], 1))
                           - (np.nanmean(o[jja]) - np.nanmean(o[djf])))
    yrs = np.unique(t.year[jja])
    mins = []
    for y in yrs:
        sel = jja & (t.year == y)
        if sel.sum() >= 2:
            mins.append(np.nanmin(M[:, sel], axis=1) - np.nanmin(o[sel]))
    out["alb_jja_min_bias"] = np.nanmean(np.vstack(mins), axis=0) if mins else np.nan
    return pd.DataFrame(out, index=D.index)


def width(x):
    return np.nanpercentile(x, 95) - np.nanpercentile(x, 5)


def main():
    assert MB_SIG is not None, "set MB_SIG (as in mb_check.py)"
    D = pd.read_csv(FILLED_CSV, index_col=0)
    D = D[D.mb.notna()].copy()
    P = [p for p in PARAMS if p in D]
    X = D[P].copy()
    for p in LOG:
        if p in X:
            X[p] = np.log(X[p])                      # factors compared in ln (as sampled)
    X["split"] = X["rrr_factor_summer"] - X["rrr_factor_winter"]
    met = pd.concat([D[["mb"]].sub(MB_OBS), albedo_metrics(D, obs_albedo())], axis=1)
    if SAR_CSV:
        try:
            S = pd.read_csv(SAR_CSV, index_col=0)
            gid = D["global_id"] if "global_id" in D else pd.Series(D.index, index=D.index)
            S = S.reindex(gid.values); S.index = D.index
            S = S.filter(regex="^sar_(bias|rmse|zrms|cat_agree|onset_bias|meltdays_bias)")
            for c in [c for c in S if "cat_agree" in c]:          # agreement -> misfit (0 = perfect)
                S[c.replace("cat_agree", "cat_miss")] = 1 - S.pop(c)
            met = pd.concat([met, S], axis=1)
        except FileNotFoundError:
            print("no SAR metrics:", SAR_CSV)
    met.to_csv(f"{OUT}_metrics.csv")
    ok = (met.mb.abs() <= MB_K * MB_SIG).values
    print(f"{len(D)} runs, MB-ok (within {MB_K} sigma): {ok.sum()}")

    def spearman(rows):
        A = pd.concat([met[rows], X[rows]], axis=1).rank()
        C = A.corr().loc[met.columns, list(X.columns)]
        return C.drop(index=[], errors="ignore")
    C_all = spearman(np.ones(len(D), bool))
    C_ok = spearman(ok).drop(index="mb")
    C_all.round(2).to_csv(f"{OUT}_spearman_all.csv"); C_ok.round(2).to_csv(f"{OUT}_spearman_mbok.csv")
    pd.set_option("display.width", 250)
    print("\n1. Sensitivity, all runs (Spearman; |rho| >= 0.2 shown):")
    print(C_all.where(C_all.abs() >= 0.2).round(2).dropna(how="all", axis=1).fillna("").to_string())
    print(f"\n2./3. Among the MB-ok runs (n = {ok.sum()}; |rho| >= 0.25 shown; 'split' = summer vs winter):")
    print(C_ok.where(C_ok.abs() >= 0.25).round(2).dropna(how="all", axis=1).fillna("").to_string())

    # width of each parameter after keeping the best KEEP share per metric (among MB-ok runs)
    Xo, Mo = X[ok], met[ok].drop(columns="mb")
    rows = {"prior (all runs)": {p: 1.0 for p in X},
            "MB-ok": {p: width(Xo[p]) / width(X[p]) for p in X}}
    nk = max(5, int(KEEP * ok.sum()))
    for m in Mo:
        best = Mo[m].abs().nsmallest(nk).index
        rows[f"MB-ok + {m}"] = {p: width(Xo.loc[best, p]) / width(X[p]) for p in X}
    best = Mo.abs().rank().sum(axis=1).nsmallest(nk).index
    rows["MB-ok + all metrics"] = {p: width(Xo.loc[best, p]) / width(X[p]) for p in X}
    W = pd.DataFrame(rows).T
    W.round(2).to_csv(f"{OUT}_shrinkage.csv")
    print(f"\nWidth (5-95 %) relative to the prior; best {nk} of the MB-ok runs per metric (< 1 = narrower):")
    print(W.round(2).to_string())
    plot(C_ok, W, ok.sum())


def plot(C_ok, W, n_ok):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1 + 0.6 * C_ok.shape[1], 1 + 0.38 * C_ok.shape[0]))
    im = ax.imshow(C_ok.values, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    ax.set_xticks(range(C_ok.shape[1])); ax.set_xticklabels(C_ok.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(C_ok.shape[0])); ax.set_yticklabels(C_ok.index, fontsize=8)
    for i in range(C_ok.shape[0]):
        for j in range(C_ok.shape[1]):
            v = C_ok.values[i, j]
            if abs(v) >= 0.25:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, label="Spearman rho")
    ax.set_title(f"Metric vs parameter among the MB-ok runs (n = {n_ok})", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}_spearman_mbok.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(1 + 0.6 * W.shape[1], 1 + 0.38 * W.shape[0]))
    im = ax.imshow(W.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(W.shape[1])); ax.set_xticklabels(W.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(W.shape[0])); ax.set_yticklabels(W.index, fontsize=8)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            ax.text(j, i, f"{W.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="w" if W.values[i, j] < 0.5 else "k")
    fig.colorbar(im, ax=ax, label="5-95 % width / prior width")
    ax.set_title("How much each metric narrows each parameter", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}_shrinkage.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
