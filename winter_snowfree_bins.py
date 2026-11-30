"""
Bare tongue in the Sentinel-1 reference window (Jan-Feb), per year and 20 m NASADEM bin, from the filtered per-pixel
albedo (Sentinel-2 and Landsat, same grid). Observation-only (no COSIPY), for sar_wsla.py: bins below the winter
snowline are left out of the SAR metrics of that year.

Classification per pixel and year: median albedo over the Jan-Feb scenes (one map per winter, so the scene dates
do not matter).
  * "safe snow"  median >= SNOW_MIN (NR: only safely snow above ~0.75 at Dongkemadi; thin snow on ice and bright,
                 sublimation-cleaned ice reach 0.55-0.75). Everything below counts as not safely snow.
  * SNOW_MIN is on the Landsat scale. Sentinel-2 is darker in winter: its threshold = SNOW_MIN + the median
    Sentinel-2 minus Landsat difference on bright pixels (Landsat > 0.65) of same-day pairs (within 1 day) in
    Dec-Feb (Dongkemadi: -0.10, so 0.65).
  * also reported: clear ice = median below the trough between the ice and the snow mode (S2 0.53, LS 0.59 at
    Dongkemadi).
Combined value: Sentinel-2 where it has scenes that winter, else Landsat. Winter snowline = top of the contiguous run
of bins (from the tongue up) in which at least BIN_CUT of the pixels are not safely snow.
"""
import warnings

import numpy as np
import pandas as pd
import xarray as xr

# ---------------- configuration -----------------------------------------------------------------------------
GLACIER = "Dongkemadi"
FILES = {"S2": f"/data/scratch/richteny/Ren_21_Albedo/perpixel/{GLACIER}_S2_filtered_albedos.nc",   # adapt the folder
         "LS": f"/data/scratch/richteny/Ren_21_Albedo/perpixel/{GLACIER}_LS_filtered_albedos.nc"}
OUT = f"/data/scratch/richteny/S1_wetsnow_acq/{GLACIER}_winter_snowfree_bins.csv"
YEARS = range(2017, 2025)        # Sentinel-1 years
MONTHS = (1, 2)                  # = the radar's dry reference window
BIN = 20.0                       # m, as the GEE radar tables (NASADEM)
SNOW_MIN = 0.75                  # Landsat scale: safely snow above
BIN_CUT = 0.5                    # share of not-safely-snow pixels for a bin to count as bare


def medians(D, years):
    t = pd.DatetimeIndex(D.time.values)
    out = {}
    for y in years:
        sel = t.month.isin(MONTHS) & (t.year == y)
        if sel.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[y] = (np.nanmedian(D.albedo.values[sel], axis=0), int(sel.sum()))
    return out


def trough(D, g):
    t = pd.DatetimeIndex(D.time.values)
    v = D.albedo.values[t.month.isin(MONTHS) & t.year.isin(list(YEARS))][:, g].ravel()
    v = v[np.isfinite(v)]
    hist, e = np.histogram(v, bins=np.arange(0.2, 0.8, 0.02))
    c = 0.5 * (e[:-1] + e[1:])
    hs = np.convolve(hist, np.ones(3) / 3, "same")
    lo = c < 0.5
    p1, p2 = c[lo][np.argmax(hs[lo])], c[~lo][np.argmax(hs[~lo])]
    m = (c > p1) & (c < p2)
    return float(c[m][np.argmin(hs[m])])


def s2_offset(S, L, g):
    """median S2 - LS on bright pixels of same-day pairs in Dec-Feb."""
    tS, tL = pd.DatetimeIndex(S.time.values), pd.DatetimeIndex(L.time.values)
    d = []
    for i, t in enumerate(tS):
        if t.month not in (12, 1, 2):
            continue
        j = int(np.argmin(np.abs(tL - t)))
        if abs((tL[j] - t).days) > 1:
            continue
        a, b = S.albedo.values[i][g], L.albedo.values[j][g]
        m = np.isfinite(a) & np.isfinite(b) & (b > 0.65)
        if m.sum() > 100:
            d.append(np.median(a[m] - b[m]))
    return float(np.median(d)), len(d)


def main():
    D = {s: xr.open_dataset(f) for s, f in FILES.items()}
    h = D["LS"].HGT.isel(time=0).values
    g = np.isfinite(h)
    zb = np.floor(h / BIN) * BIN
    off, n = s2_offset(D["S2"], D["LS"], g)
    thr = {"LS": SNOW_MIN, "S2": SNOW_MIN + off}
    ice = {s: trough(D[s], g) for s in D}
    print(f"S2 - LS in Dec-Feb (bright pixels, {n} pairs): {off:+.3f} -> safe-snow threshold LS {thr['LS']:.2f}, "
          f"S2 {thr['S2']:.2f}; clear-ice threshold LS {ice['LS']:.2f}, S2 {ice['S2']:.2f}")
    rows = []
    for s in D:
        for y, (med, nsc) in medians(D[s], YEARS).items():
            ok = np.isfinite(med)
            bare = np.where(ok, (med < thr[s]).astype(float), np.nan)[g]
            clear = np.where(ok, (med < ice[s]).astype(float), np.nan)[g]
            G = pd.DataFrame({"zbin": zb[g], "bare": bare, "ice": clear}).groupby("zbin").mean()
            rows.append(G.assign(year=y, sensor=s, n=nsc).reset_index())
    A = pd.concat(rows)
    W = A.pivot_table(index=["year", "zbin"], columns="sensor", values=["bare", "ice", "n"])
    W.columns = [f"{a}_{b}" for a, b in W.columns]
    W = W.reset_index()
    use_s2 = W.get("n_S2", pd.Series(0, index=W.index)).fillna(0) > 0
    W["bare"] = np.where(use_s2, W.get("bare_S2"), W.get("bare_LS"))
    W["ice"] = np.where(use_s2, W.get("ice_S2"), W.get("ice_LS"))
    lines = {}
    for y, G in W.groupby("year"):
        G = G.sort_values("zbin")
        run = (G.bare >= BIN_CUT).cumprod().astype(bool)
        lines[y] = float(G.zbin[run].max() + BIN) if run.any() else float(G.zbin.min())
    W["winter_snowline"] = W.year.map(lines)
    W.to_csv(OUT, index=False)
    area = W.assign(w=W.zbin.map(pd.Series(zb[g]).value_counts())).groupby("year").apply(
        lambda G: pd.Series({"not_safe_snow": np.average(G.bare, weights=G.w), "clear_ice": np.average(G.ice, weights=G.w)}))
    area["winter_snowline"] = pd.Series(lines)
    print(area.round(2).to_string())
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
