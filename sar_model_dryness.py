"""
Why is the model so much drier than the radar in summer?  For the runs that hit the MB (and a few others), split
the glacier area at every Sentinel-1 acquisition in MONTHS into four classes (N_Points-weighted, per pass):

  wet            a wet layer in the column (WET_VAR finite)                -> radar-equivalent "wet" now
  ice_melting    no snow (SNOWHEIGHT < SNOW_MIN), melt in the last 24 h    -> radar sees wet ice (ice rule);
                                                                              the model has no water in ice
  snow_dry_melt  snow, melt in the last 24 h, but no water left            -> refrozen or drained
  dry_no_melt    no melt in the last 24 h

If ice_melting is large, the model equivalent misses melting bare ice (the radar ice rule needs a wet SNOW bin
above it to anchor, and a fully snow-free model glacier has none). If snow_dry_melt is large, water leaves the
snow too fast (refreezing / drainage). Also writes the per-acquisition figure for REF_RUN (an MB-ok run).
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

GLACIER = "Dongkemadi"
BASE = "/data/scratch/richteny/thesis/cosipy_test_space"
SUMMARY_DIR = f"{BASE}/{GLACIER}_LHS-wide_summary"
FILLED_CSV = f"{BASE}/{GLACIER}_LHS-wide_filled_params.csv"
OUT = f"{BASE}/{GLACIER}_LHS-wide_sardry"
MB_OBS, MB_SIG, MB_K = -0.493, None, 3      # MB_SIG as in mb_check.py
WET_VAR = "WET_TOP_0"
SNOW_MIN = 0.01                              # m: below = snow-free (ice / firn at the surface)
MELT_MIN = 1e-4                              # m w.e. in the 24 h before the pass
MONTHS = (6, 7, 8)                           # midsummer: the radar sees ~all wet here
N_OTHER = 30                                 # also this many runs that are NOT MB-ok, for contrast


def classes(S):
    wet = np.isfinite(S[WET_VAR].values)
    snow = np.nan_to_num(S["SNOWHEIGHT"].values) >= SNOW_MIN
    melt = np.nan_to_num(S["melt_24h"].values) >= MELT_MIN
    w = np.nan_to_num(S["N_Points"].values)
    t = pd.DatetimeIndex(S.date.values)
    sel = t.month.isin(MONTHS)
    out = {}
    for k, p in enumerate(S["pass"].values):
        W = w[sel, k]
        tot = W.sum()
        c = {"wet": wet[sel, k],
             "ice_melting": ~wet[sel, k] & ~snow[sel, k] & melt[sel, k],
             "snow_dry_melt": ~wet[sel, k] & snow[sel, k] & melt[sel, k],
             "dry_no_melt": ~wet[sel, k] & ~melt[sel, k]}
        for name, m in c.items():
            out[f"{p}_{name}"] = float((W * m).sum() / tot) if tot > 0 else np.nan
        out[f"{p}_snowfree"] = float((W * ~snow[sel, k]).sum() / tot) if tot > 0 else np.nan
    return out


def main():
    assert MB_SIG is not None, "set MB_SIG"
    D = pd.read_csv(FILLED_CSV, index_col=0)
    gid = D["global_id"] if "global_id" in D else pd.Series(D.index, index=D.index)
    mb = pd.Series(D["mb"].values, index=gid.values)
    ok = mb[(mb - MB_OBS).abs() <= MB_K * MB_SIG].index
    other = mb.drop(ok).dropna().sample(min(N_OTHER, len(mb) - len(ok)), random_state=0).index
    rows = []
    for f in sorted(glob.glob(os.path.join(SUMMARY_DIR, "*.nc"))):
        with xr.open_dataset(f) as S:
            run = int(S.run.values[0])
            if run not in ok and run not in other:
                continue
            S = S.isel(run=0).load()
        rows.append(dict(run=run, mb=mb.get(run, np.nan), mb_ok=run in ok, **classes(S)))
    R = pd.DataFrame(rows).set_index("run")
    R.to_csv(f"{OUT}_classes.csv")
    pd.set_option("display.width", 200)
    print(f"Area shares in months {MONTHS}, mean over runs (n MB-ok = {R.mb_ok.sum()}, others = {(~R.mb_ok).sum()}):")
    print(R.groupby("mb_ok").mean().drop(columns="mb").T.round(2).to_string())
    print("\nMB-ok runs, sorted by MB:")
    print(R[R.mb_ok].sort_values("mb").round(2).to_string())
    print(f"\nFor the figure, set REF_RUN in sar_wsla.py to an MB-ok run, e.g. {R[R.mb_ok].mb.sub(MB_OBS).abs().idxmin()}")


if __name__ == "__main__":
    main()
