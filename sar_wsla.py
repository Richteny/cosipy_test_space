"""
Sentinel-1 wet-snow extent: observed vs modelled, per acquisition, for every run of an LHS set
(model equivalent as in claude/sar-wsla-model-equivalent.md, 29 Oct 2026).

Inputs
  * per-run summary NetCDFs of create_summary_lhs_alloutputs.py (SUMMARY_DIR): per 20 m band ("point") at the two
    S1 pass hours (pass = desc ~06 / asc ~18 local solar time): WET_TOP_0 / _01 / _04 (depth of the shallowest layer
    with liquid water > 0 / 0.1 % / 0.4 %; NaN = dry), SNOWHEIGHT, N_Points, HGT.
  * the GEE tables of S1_wetsnow_acquisitions.js ({glacier}_S1wet_acq_{year}.csv): per acquisition and 20 m bin
    n_glacier, n_valid and n_wet_{VH|VV}_{2|25|3} (change detection against the Jan-Feb reference, 2 / 2.5 / 3 dB).

Per acquisition and run
  1. wet / dry per 20 m bin.  Observed: wet share n_wet / n_valid.  Model: the band is wet if it has a wet layer
     (WET_VAR finite, optionally only down to WET_DEPTH_MAX m) -- C-band passes dry snow and stops at the first
     wet layer, so the radar sees the shallowest wet layer (Maetzler 1987).
  2. ice rule (Wells et al. 2026), the same on both sides: every bin below the lowest bin that is >= ICE_SHARE wet
     counts as wet (snow-free melting ice is classified dry by the radar and has no wet snow layer in the model).
  3. melt extent F = wet area / radar-visible area, both with the SAME visible area (model bins weighted by
     N_Points x visible share n_valid / n_glacier of that acquisition).
  4. melt-extent altitude (Wells et al. 2026, hypsometric): the elevation below which a share F of the visible
     area lies. 0 % wet -> "dry", 100 % -> "all wet" (kept as categories, not as numbers).
  Observation spread per acquisition: half the difference between the altitudes from the 2 dB and the 3 dB
  threshold, at least SIGMA_FLOOR (one 20 m bin).

Per run (months in MONTHS, each pass separately and together):
  n, bias and RMSE of the altitude (m, both numeric), the share of acquisitions where the category (dry / partly /
  all wet) agrees, the RMS of the standardised error z = (model - obs) / sigma_obs, and per year the melt onset
  (first acquisition with F >= 0.5, the median elevation; Wells et al. 2026) and the melt days (F integrated over
  the season), model - observed.
  -> {OUT}_runs.csv (one row per run, joinable to the filled_params CSV via run = global_id) and, for REF_RUN,
     {OUT}_acq_run{REF_RUN}.csv (every acquisition) + a figure.

Check printed first: the share of modelled wet bands in Jan-Feb. The radar cannot see wetness then (Jan-Feb is the
reference); if the model is often wet in Jan-Feb (water kept in firn), set WET_DEPTH_MAX.

    python sar_wsla.py
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

# ---------------- configuration -----------------------------------------------------------------------------
GLACIER = "Dongkemadi"
BASE = "/data/scratch/richteny/thesis/cosipy_test_space"
SUMMARY_DIR = f"{BASE}/{GLACIER}_LHS-wide_summary"                  # per-run NetCDFs (create_summary_...py)
SAR_GLOB = f"/data/scratch/richteny/S1_wetsnow_acq/**/{GLACIER}_S1wet_acq_*.csv"   # GEE tables (any subfolder)
OUT = f"{BASE}/{GLACIER}_LHS-wide_sar"
WET_VAR = "WET_TOP_0"            # model "wet": a layer with liquid water > 0 (_01: > 0.1 %, _04: > 0.4 %)
WET_DEPTH_MAX = None             # m; None = anywhere in the column; e.g. 3.0 = only wet layers starting <= 3 m
OBS_POL, OBS_THR = "VV", "3"     # observed wet: n_wet_{POL}_{THR}; spread from the 2 dB vs 3 dB thresholds
ICE_RULE, ICE_SHARE, ICE_MIN_PX = True, 0.9, 10
MIN_VALID_PX = 10                # valid radar pixels needed in a 20 m bin
MIN_VALID_SHARE = 0.3            # visible share of the glacier area needed for an acquisition
SIGMA_FLOOR = 20.0               # m, one bin
MONTHS = (4, 5, 6, 7, 8, 9, 10)  # acquisitions used; (4, 5, 6, 9, 10) = shoulder seasons only
ONSET_SHARE = 0.5
DRY_QUANTILE = 0.9               # observed false wet share in Jan-Feb (noise): this quantile per pass is the
                                 # "dry" threshold for F, used for observation AND model
REF_RUN = None                   # global_id for the per-acquisition table / figure; None = first run
BIN = 20.0                       # m, bin width of the GEE table (= COSIPY band spacing)
PASS_MAP = {"DESCENDING": "desc", "ASCENDING": "asc"}
# bare tongue in the Jan-Feb reference (winter_snowfree_bins.py, optical, observation-only): bins below that year's
# winter snowline are left out of the SAR metrics (observation AND model). None = use all bins.
WINTER_SNOWFREE_CSV = f"/data/scratch/richteny/S1_wetsnow_acq/{GLACIER}_winter_snowfree_bins.csv"
EXCLUDE_YEARS = (2021,)               # e.g. (2021,): years whose reference is too bare to use at all


# ---------------- observations --------------------------------------------------------------------------------
def load_obs():
    files = sorted(set(glob.glob(SAR_GLOB, recursive=True)))
    assert files, f"no SAR tables for {SAR_GLOB}"
    S = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    S["date"] = pd.to_datetime(S["date"])
    S["pass"] = S["pass"].map(PASS_MAP)
    S = S[S.date.dt.month.isin(MONTHS) | S.date.dt.month.isin((1, 2))]
    S["zbin"] = S["zbin"].astype(float)
    S = S[~S.date.dt.year.isin(EXCLUDE_YEARS)]
    if WINTER_SNOWFREE_CSV and os.path.exists(WINTER_SNOWFREE_CSV):
        line = pd.read_csv(WINTER_SNOWFREE_CSV).groupby("year").winter_snowline.first()
        zmin = S.date.dt.year.map(line).fillna(-np.inf)
        print(f"winter snowline per year (bins below left out): {line.to_dict()}")
        S = S[S.zbin >= zmin]
    elif WINTER_SNOWFREE_CSV:
        print(f"no {WINTER_SNOWFREE_CSV}: all bins used")
    print(f"SAR: {len(files)} files, {S.groupby(['date', 'pass']).ngroups} acquisitions, years "
          f"{S.date.dt.year.min()}-{S.date.dt.year.max()}")
    return S


def ice_rule(z, wet_share, n_valid):
    """bins below the lowest bin with wet share >= ICE_SHARE (and >= ICE_MIN_PX valid pixels) -> wet."""
    if not ICE_RULE:
        return wet_share
    ok = (wet_share >= ICE_SHARE) & (n_valid >= ICE_MIN_PX)
    if not ok.any():
        return wet_share
    zlow = z[ok].min()
    return np.where(z < zlow, 1.0, wet_share)


F_DRY = {"desc": 1e-6, "asc": 1e-6}     # set in main() from the Jan-Feb observations


def extent_altitude(z, area, wet_share, p=None):
    """melt extent F and its hypsometric altitude; category 0 dry / 1 partly / 2 all wet."""
    a = area.sum()
    if a <= 0:
        return np.nan, np.nan, -1
    F = float((area * wet_share).sum() / a)
    if F <= F_DRY.get(p, 1e-6):
        return F, np.nan, 0
    if F >= 1 - 1e-6:
        return F, np.nan, 2
    o = np.argsort(z)
    c = np.cumsum(area[o]) / a                                     # share of visible area below the bin top
    zt = z[o] + BIN                                                # bin top
    return F, float(np.interp(F, np.concatenate([[0.0], c]), np.concatenate([[z[o][0]], zt]))), 1


def obs_acquisitions(S):
    """per acquisition: bins, visible area, observed F / altitude (3 dB) and spread (2 dB)."""
    out = {}
    for (d, p), g in S.groupby(["date", "pass"]):
        g = g[(g.n_glacier > 0)]
        vis = g.n_valid / g.n_glacier
        g = g[(g.n_valid >= MIN_VALID_PX)]
        if g.empty or g.n_valid.sum() < MIN_VALID_SHARE * S.loc[(S.date == d) & (S["pass"] == p), "n_glacier"].sum():
            continue
        z, nv = g.zbin.values, g.n_valid.values
        res = {}
        for thr in (OBS_THR, "2"):
            ws = ice_rule(z, (g[f"n_wet_{OBS_POL}_{thr}"] / g.n_valid).clip(0, 1).values, nv)
            res[thr] = extent_altitude(z, nv.astype(float), ws, p)
        F, alt, cat = res[OBS_THR]
        alt2 = res["2"][1]
        sig = max(SIGMA_FLOOR, 0.5 * abs(alt - alt2)) if np.isfinite(alt) and np.isfinite(alt2) else SIGMA_FLOOR
        out[(d, p)] = dict(z=z, vis=(g.n_valid / g.n_glacier).clip(0, 1).values, F=F, alt=alt, cat=cat, sigma=sig)
    print(f"SAR: {len(out)} acquisitions with enough visible area")
    return out


# ---------------- model ---------------------------------------------------------------------------------------------
def model_wet(S):
    w = S[WET_VAR]
    return (w <= WET_DEPTH_MAX) if WET_DEPTH_MAX is not None else np.isfinite(w)


def model_acquisitions(S, obs):
    """per acquisition: model F / altitude on the observed bins and visible area."""
    zb = np.floor(S.HGT.values / BIN) * BIN                         # band -> GEE bin (lower edge)
    wet = model_wet(S).values                                         # (date, pass, point)
    npts = S["N_Points"].values
    dates = pd.DatetimeIndex(S.date.values)
    di = {d: i for i, d in enumerate(dates)}
    pi = {p: k for k, p in enumerate(S["pass"].values)}
    rows = []
    for (d, p), o in obs.items():
        if d not in di or p not in pi:
            continue
        i, k = di[d], pi[p]
        wsh, area = [], []
        for zz, v in zip(o["z"], o["vis"]):
            m = zb == zz
            n = np.nansum(npts[i, k, m])
            wsh.append(np.nansum(npts[i, k, m] * wet[i, k, m]) / n if n > 0 else np.nan)
            area.append(n * v)
        wsh, area = np.array(wsh), np.array(area)
        ok = np.isfinite(wsh)
        if not ok.any():
            continue
        ws = ice_rule(o["z"][ok], wsh[ok], np.full(ok.sum(), ICE_MIN_PX))
        F, alt, cat = extent_altitude(o["z"][ok], area[ok], ws, p)
        rows.append(dict(date=d, pass_=p, F_obs=o["F"], alt_obs=o["alt"], cat_obs=o["cat"], sigma=o["sigma"],
                         F_mod=F, alt_mod=alt, cat_mod=cat))
    return pd.DataFrame(rows).rename(columns={"pass_": "pass"})


def season_metrics(A):
    """melt onset and melt days per year and pass, model - observed."""
    out = []
    for (y, p), g in A[A.date.dt.month.isin(MONTHS)].groupby([A.date.dt.year, "pass"]):
        g = g.sort_values("date")
        dt = g.date.diff().dt.days.fillna(g.date.diff().dt.days.median()).values
        r = {}
        for s in ("obs", "mod"):
            on = g.loc[g[f"F_{s}"] >= ONSET_SHARE, "date"]
            r[f"onset_{s}"] = on.iloc[0].dayofyear if len(on) else np.nan
            r[f"meltdays_{s}"] = float(np.nansum(g[f"F_{s}"].values * dt))
        out.append(dict(year=y, pass_=p, d_onset=r["onset_mod"] - r["onset_obs"],
                        d_meltdays=r["meltdays_mod"] - r["meltdays_obs"]))
    return pd.DataFrame(out)


def run_metrics(A):
    A = A[A.date.dt.month.isin(MONTHS)]
    res = {}
    for p in ("desc", "asc", "all"):
        g = A if p == "all" else A[A["pass"] == p]
        both = g[(g.cat_obs == 1) & (g.cat_mod == 1)]
        e = both.alt_mod - both.alt_obs
        # standardised error: altitude where both numeric; a category mismatch counts as 3 sigma
        z = np.where((g.cat_obs == 1) & (g.cat_mod == 1), (g.alt_mod - g.alt_obs) / g.sigma,
                     np.where(g.cat_obs == g.cat_mod, 0.0, 3.0))
        res.update({f"sar_n_{p}": len(g), f"sar_bias_{p}": float(e.mean()) if len(e) else np.nan,
                    f"sar_rmse_{p}": float(np.sqrt((e ** 2).mean())) if len(e) else np.nan,
                    f"sar_cat_agree_{p}": float((g.cat_obs == g.cat_mod).mean()) if len(g) else np.nan,
                    f"sar_zrms_{p}": float(np.sqrt(np.mean(z ** 2))) if len(g) else np.nan})
    M = season_metrics(A)
    for p in ("desc", "asc"):
        m = M[M.pass_ == p]
        res[f"sar_onset_bias_{p}"] = float(m.d_onset.mean()) if len(m) else np.nan
        res[f"sar_meltdays_bias_{p}"] = float(m.d_meltdays.mean()) if len(m) else np.nan
    return res


def main():
    S_obs = load_obs()
    obs = obs_acquisitions(S_obs)                    # first pass: F without a dry threshold
    for p in ("desc", "asc"):
        jf = [o["F"] for (d, pp), o in obs.items() if pp == p and d.month in (1, 2) and np.isfinite(o["F"])]
        F_DRY[p] = float(np.quantile(jf, DRY_QUANTILE)) if len(jf) >= 3 else 0.05
    print("dry threshold F from the Jan-Feb observations (radar noise):", {k: round(v, 3) for k, v in F_DRY.items()})
    obs = obs_acquisitions(S_obs)                    # again, with the threshold
    files = sorted(glob.glob(os.path.join(SUMMARY_DIR, "*.nc")))
    assert files, f"no summary files in {SUMMARY_DIR}"
    rows, ref_done = [], False
    for k, f in enumerate(files):
        with xr.open_dataset(f) as S:
            run = int(S.run.values[0])
            S = S.isel(run=0).load()
        if WET_VAR not in S:
            raise SystemExit(f"{WET_VAR} not in {f}: was it in output_internal of the runs?")
        A = model_acquisitions(S, obs)
        if k == 0:
            jf = A[A.date.dt.month.isin((1, 2))]
            print(f"check: modelled melt extent in Jan-Feb (radar reference, should be ~0): mean "
                  f"{jf.F_mod.mean():.3f}, share of acquisitions with F > 0.05: {(jf.F_mod > 0.05).mean():.2f}"
                  "  -> if clearly > 0, set WET_DEPTH_MAX")
        rows.append(dict(run=run, **run_metrics(A)))
        if not ref_done and (REF_RUN is None or run == REF_RUN):
            A.to_csv(f"{OUT}_acq_run{run}.csv", index=False)
            plot_ref(A, run)
            ref_done = True
        if (k + 1) % 100 == 0:
            print(f"{k + 1} runs done")
    R = pd.DataFrame(rows).set_index("run").sort_index()
    R.to_csv(f"{OUT}_runs.csv")
    print(f"written {OUT}_runs.csv ({len(R)} runs)")
    print(R.describe().T[["mean", "min", "50%", "max"]].round(2).to_string())


def plot_ref(A, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    for a, p in zip(axes, ("desc", "asc")):
        g = A[A["pass"] == p].sort_values("date")
        a.plot(g.date, g.F_obs, "o", ms=3, c="k", label="observed")
        a.plot(g.date, g.F_mod, "-", lw=1, c="#c1440e", label=f"model (run {run})")
        a.set_ylabel(f"melt extent F ({p})"); a.set_ylim(-0.02, 1.02); a.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}_acq_run{run}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
