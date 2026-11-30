"""
wide_lhs_priors.py (v13, 4 Nov 2026) -- priors and LHS design for the COSIPY calibration of the ten HMA glaciers.

Form (methods text, Sect. 3): every prior is a truncated normal TN(mu, sigma; lo, hi) -- for factors in ln space, i.e. a
truncated log-normal -- except precip_lapse_rate and precip_peak_elevation, which are uniform (only bounds known).
The wide LHS draws from exactly these priors (LHS in probability space), and the emulator / MCMC uses them as the prior
density, so the LHS runs are prior samples.

Forcing corrections (bias_T2_summer/_winter, ws_factor, bias_LWin_summer/_winter, rrr_factor_summer)
  Values: our stations (one value per glacier = mean of its stations; Mera: Naulek + 5770 only; from
    prior_evidence_stations.csv of B_02) and published, measured comparisons in HMA (LIT_MEAN; both ends of the
    reported range). Comparisons outside HMA (tier 3) are a check only.
  Glacier WITHOUT own values: flat between the lowest and the highest value (every observed value equally
    plausible), normal tails of width sigma outside (sigma: T2 1.5 K, Sjursen et al. 2023; LWin 25 W m-2, Oberrauch
    et al. 2024; wind a factor of 2 and summer precipitation 0.724 in ln, both from HMA studies), truncated at the bounds.
  Glacier WITH own values: TN(own value, max(half the pooled range, sigma)) -- wide (round 1, NR option b).
  Bounds: published truncations; factors (wind, summer precipitation) 0.2-5.
rrr_factor_winter: every glacier, HMA_SR_D (Liu et al. 2021): mu = ln of the geometric mean of the area- and
  pixel-weighted ratio, sigma = sqrt(0.724^2 + (ln(area / pixel) / 2)^2), bounds 0.2-5.
Albedo parameters: TN(mean of the HMA values, SD of all published values x a small-sample prediction factor),
  bounded by BOUNDS; values = published
  (LIT_VALUES). Firn albedo in COSIPY is the lowest value snow ages towards; station albedo of aged snow does not
  reach it (new snow falls first), so station albedo is not used.
precip_lapse_rate: U(0, LAPSE_MAX = 26 % per 100 m); precip_peak_elevation: U(tongue - 200 m, top + 200 m).
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

VERSION = "v13.5b"  # 5 Nov 2026: + Parlung pooled summer prior (OWN_EXCLUDE)
EVIDENCE_DIR = os.path.dirname(os.path.abspath(__file__))
GLACIERS = ["Abramov", "Bordu", "Dongkemadi", "Guliya", "Halji", "InteriorGlacier", "Kolahoi", "Mera", "ParlungNo4",
            "Urumqi"]

# ------------------------------------------------------------------------------------------------------- tunables
ON_GLACIER_ONLY = True     # T2, wind, energy offset: on-glacier stations only (air over ice differs)
POOL_TIERS = 2             # the pooled range spans tiers 1-2 (our stations, HMA literature); tier 3 = check only
LAPSE_MAX = 0.0026         # m-1 = 26 % per 100 m: upper end of the HMA precipitation gradients of Immerzeel et al.
                           # (2015, 4.4-26 % per 100 m); Zhang et al. 2026 measured 8.6 on a glacier (NR, 5 Nov 2026)
PEAK_MARGIN_M = 200.0      # precip_peak_elevation: U(tongue - 200 m, top + 200 m) (NR, 1 Nov 2026)
HMASR_SIGMA_LN = 0.724     # sqrt(ln(1 + 0.83^2)): spread of the snowfall correction factor of MERRA-2 over HMA,
                           # log-normal with CV 0.83 (Liu & Margulis 2019, Front. Earth Sci. 7:280; the prior of HMA_SR)
# rrr_factor_winter bounds: 0.2-5, as for the summer factor and the wind factor (NR, 5 Nov 2026; see BOUNDS)
T2_SPLIT, LW_SPLIT, SAMPLE_T_K, PRECIP_PROFILE = True, True, True, True
# glacier values kept in the pooled range but NOT used as the glacier's own prior (the glacier gets the pooled prior):
# Parlung No. 4 summer gauge 0.33 from 122 JJAS days, contradicted by Miles et al. 2021 (annual net >= 0.9) and
# HMA_SR_D (winter 0.66) (NR, 5 Nov 2026)
OWN_EXCLUDE = {"rrr_factor_summer": ["ParlungNo4"]}
ROBUST_WEIGHT = 0.0        # optional robust mixture (Schmidli et al. 2014) in logpdf; 0 = off

LOG = {"rrr_factor_summer", "rrr_factor_winter", "ws_factor"}

# spread sigma of the forcing corrections (sampling units): the width of the tails of the pooled prior and the SD of
# an own prior (at least half the pooled range). Precipitation must rest on HMA values (NR, 4 Nov 2026).
SIGMA_LIT_SOURCES = {
    "bias_T2": {"Sjursen et al. 2023 (glacier model calibration prior)": 1.5},   # NR, 5 Nov 2026; Oberrauch et al.
                                                 # 2025 conservative 1.36, Oberrauch et al. 2024 2.0
    "bias_LWin": {"Oberrauch et al. 2024 (adopted)": 25.0},
    # HMA: published glacier wind errors are about a factor of 2 (Arndt & Schneider 2023: x2.1-2.4; Thiel et al.
    # 2020: x2; Khadka et al. 2022: HARv2 x1.5-3 too windy)
    "ws_factor": {"factor of 2 (Arndt & Schneider 2023; Thiel et al. 2020; Khadka et al. 2022)": float(np.log(2.0))},
    # HMA: spread of the snowfall correction factor of MERRA-2 over HMA, log-normal, CV 0.83 (Liu & Margulis 2019)
    "rrr_factor_summer": {"Liu & Margulis 2019": 0.724}}
# for reference only (not used): other published prior SDs -- T2 1.36 / 2.73 K (Oberrauch et al. 2025), 1.5 K (Sjursen
# et al. 2023); LWin 29 / 117 W m-2 (Oberrauch et al. 2025); precipitation 0.61 (Oberrauch et al. 2024), 0.584 / 1.174
# (Oberrauch et al. 2025)


def _q(p):
    return p.replace("_summer", "").replace("_winter", "") if p.startswith(("bias_T2", "bias_LWin")) else p


SIGMA_LIT = {p: float(np.median(list(SIGMA_LIT_SOURCES[_q(p)].values()))) for p in
             ("bias_T2_summer", "bias_T2_winter", "bias_LWin_summer", "bias_LWin_winter", "ws_factor",
              "rrr_factor_summer")}
TAIL_BOUND_SIGMAS = 2.0    # parameters without a published truncation: bounds = plateau +- 2 sigma

# bounds (linear units; factors are handled in ln): published truncations
BOUNDS = {
    "bias_T2_summer": (-3.5, 3.5), "bias_T2_winter": (-3.5, 3.5),            # Oberrauch et al. 2025
    "bias_LWin_summer": (-150.0, 150.0), "bias_LWin_winter": (-150.0, 150.0),  # Oberrauch et al. 2025, relaxed prior:
                                                 # widened from +-75 for total-energy errors (cloud) (NR, 5 Nov 2026)
    "ws_factor": (0.2, 5.0),                     # x5 for raw ERA5-Land wind at Halji (Arndt et al. 2021) and its inverse
    "rrr_factor_summer": (0.2, 5.0),
    "rrr_factor_winter": (0.1, 5.0),             # 5 as for the summer factor; lower end 0.1 because Himalayan values
                                                 # reach 0.24-0.26 (uncorrected gauges: Gurung et al. 2023, Khadka et
                                                 # al. 2022) and Mera's HMA_SR_D years 0.18 (NR, 5 Nov 2026)             # Oberrauch et al. 2025: 0.22-4.5, rounded to the log-symmetric 0.2-5;
                                                 # contains every HMA value (0.24-4.3, incl. calibrated factors)
    "alb_snow": (0.75, 0.92),                    # Oerlemans & Knap 1998 lower; FSM maximum (Essery 2015)
    "alb_firn": (0.40, 0.75),                    # Johnson & Rupper 2020 (0.40) ... compiled range, Richter et al.
    "albedo_depth": (1.0, 15.0),                 # cm: Zhang et al. 2026 (1 cm) ... 8 +- 6 cm (Moelg et al. 2012)
    "t_wet": (1.0, 25.0),                        # d
    "t_star_K": (0.0, 14.0)}                     # d K-1: 0 (Moelg 2012, Zhang 2026) ... 14 (Mattea 2021); run42 test:
                                                 # optimum between 0 and 14 (NR, 5 Nov 2026)

# literature values for the MEANS (tiers 2-3): measured, same quantity as our parameter, linear units.
# 'own': the value is that glacier's own evidence (same site). Left out on purpose: Arndt et al. 2021 (Halji; the same
# site and sensor as our tier-1 gauge), Zhu et al. 2022 (ERA5 x 1.16 by construction), Devkota et al. 2026 (Dudh Koshi,
# restates Khadka et al. 2022), all calibrated factors.
LIT_MEAN = {
    "rrr_factor_summer": [
        dict(source="Khadka et al. 2022", site="Everest/Mera gauges", tier=2, lo=0.26, hi=0.63, own="Mera"),
        dict(source="Gurung et al. 2023", site="Rikha Samba", tier=2, lo=0.24, hi=0.32),
        dict(source="Wu et al. 2022", site="Laohugou No. 12", tier=2, lo=0.67, hi=0.67),
        dict(source="Li Y. et al. 2022", site="Qilian Shan network", tier=2, lo=0.60, hi=0.60),
        dict(source="Silwal et al. 2026", site="upper Langtang", tier=2, lo=1 / 3.32, hi=1 / 1.89),   # +89-232 %
        dict(source="Draeger et al. 2024", site="western Canada", tier=3, lo=0.43, hi=1.61)]}
# T2, wind and energy: no published value matches our downscaled forcing (raw grid / surface wind / separate SW and LW)
# -> tier 1 only; the literature sets their spread and bounds.

# albedo: independent published values (reuses of an earlier study's values left out), units as in COSIPY
LIT_VALUES = {   # HMA values: they set the centre (mean); together with LIT_WIDEN they set the spread
    "alb_snow": {"Moelg et al. 2012 (Zhadang)": 0.85, "Johnson & Rupper 2020 (Chhota Shigri)": 0.85,
                 "Kronenberg et al. 2022 (Abramov, tuned)": 0.81, "Zhang et al. 2026 (Naimona'nyi, preprint)": 0.85,
                 "Zhu et al. 2015 (Parlung No. 4, tuned)": 0.85, "Khadka et al. 2024 (Mera, COSIPY, tuned)": 0.85,
                 "MODIS fresh snow, HMA2_MODSTC (our data)": 0.83},
                 # Landsat/Sentinel-2 fresh-snow albedo left out: same product as the albedo calibration target
    "alb_firn": {"Moelg et al. 2012": 0.55, "Johnson & Rupper 2020": 0.40, "Seko et al. 1994 (Xiao Dongkemadi)": 0.50,
                 "Zhang et al. 2026": 0.55, "Zhu et al. 2015 (Parlung No. 4, tuned)": 0.50,
                 "Khadka et al. 2024 (Mera, tuned)": 0.55},
    "albedo_depth": {"Moelg et al. 2012": 8.0, "Zhang et al. 2026": 1.0, "Zhu et al. 2015 (Parlung No. 4, tuned)": 5.7,
                     "Khadka et al. 2024 (Mera, tuned)": 4.0},
    # Single-time-scale studies (Oerlemans & Knap form) count as t_wet: in the melt season their t* acts on melting snow
    "t_wet": {"Moelg et al. 2012 (Zhadang)": 6.0, "Kronenberg et al. 2022 (Abramov, tuned)": 7.0,
              "Zhang et al. 2026 (Naimona'nyi)": 14.0, "Zhang et al. 2026 (Naimona'nyi, extreme conditions)": 3.9,
              "Zhu et al. 2015 (Parlung No. 4, tuned)": 3.11, "Khadka et al. 2024 (Mera, COSIPY, tuned)": 3.0},
    "t_star_K": {"Moelg et al. 2012 (no T term)": 0.0, "Zhang et al. 2026 (no T term)": 0.0}}
# values from outside HMA: they enter the spread but do not move the centre -> most weight on HMA, the others still
# plausible (NR, 5 Nov 2026)
LIT_WIDEN = {
    "alb_snow": {"Mattea et al. 2021 (Colle Gnifetti, tuned)": 0.83,
                 "Gastaldello et al. 2025 (Colle Gnifetti, FRICOSIPY, tuned)": 0.81},
    "alb_firn": {"Mattea et al. 2021": 0.52, "Gastaldello et al. 2025": 0.55, "Oerlemans & Knap 1998": 0.53},
    "albedo_depth": {"Oerlemans & Knap 1998": 3.2, "Richter et al. (preprint, HEF posterior)": 1.8},
    "t_wet": {"Mattea et al. 2021 (Alps, tuned)": 10.0, "Bougamont et al. 2005 (Greenland)": 15.0,
              "Oerlemans & Knap 1998 (Alps)": 21.9, "Oberrauch et al. 2026 (Swiss Alps, FSM)": 5.4},
    "t_star_K": {"Bougamont et al. 2005 (Greenland)": 7.0, "Mattea et al. 2021 (Alps, tuned)": 14.0,
                 "Gastaldello et al. 2025 (Alps, FRICOSIPY, tuned)": 5.0}}
# t_star_K: the two HMA "values" are 0 only because those models have no temperature term (not a measured 0), and
# t_star_K = 0 made winter snow too dark at Dongkemadi (run 42) -> centre = mean of all values
LIT_CENTRE_ALL = {"t_star_K"}
# not used: Wang et al. 2021 Laohugou No. 12 (reuses Huintjes & Schneider 2014), Che et al. 2019 Urumqi No. 1
# (Oerlemans & Knap defaults) -- reuses, not independent values
ALB_SIGMA_MIN = {"alb_snow": 0.03}   # alb_snow at least 0.03 (NR, 5 Nov 2026; from the values alone 0.020)

HIER = {   # forcing correction -> (evidence quantity, season)
    "bias_T2_summer": ("bias_T2", "JJAS"), "bias_T2_winter": ("bias_T2", "Oct-May"),
    "ws_factor": ("ws_factor", "year"),
    "bias_LWin_summer": ("bias_LWin", "JJAS"), "bias_LWin_winter": ("bias_LWin", "Oct-May"),
    "rrr_factor_summer": ("rrr_factor_summer", "JJAS")}

_HMASR = {"Abramov": (1.97, 1.78), "Bordu": (2.33, 2.05), "Dongkemadi": (1.27, 1.16), "Guliya": (2.58, 1.45),
          "Halji": (0.81, 0.81), "InteriorGlacier": (1.54, 1.11), "Kolahoi": (1.55, 1.50), "Mera": (0.29, 0.27),
          "ParlungNo4": (0.60, 0.72), "Urumqi": (1.70, 1.53)}       # (area-weighted, pixel-weighted), Oct 2026 run
_ZR = {"Abramov": (3640, 4667), "Bordu": (3842, 4722), "Dongkemadi": (5292, 6092), "Guliya": (5482, 6642),
       "Halji": (5266, 5666), "InteriorGlacier": (5524, 6224), "Kolahoi": (3495, 5015), "Mera": (4930, 6390),
       "ParlungNo4": (4661, 5941), "Urumqi": (3783, 4463)}


# ------------------------------------------------------------------------------------------------------- evidence
def _read(name):
    f = os.path.join(EVIDENCE_DIR, name)
    return pd.read_csv(f) if os.path.exists(f) else None


def load_evidence():
    ev = _read("prior_evidence_stations.csv")
    if ev is None:
        print(f"wide_lhs_priors: prior_evidence_stations.csv not found in {EVIDENCE_DIR} -> run B_02 v12 first; "
              "the forcing corrections fall back to literature-only priors")
        ev = pd.DataFrame(columns=["quantity", "season", "station", "glacier", "surface", "value", "lo", "hi",
                                   "se", "n_years"])
    for c in ("se", "n_years", "lo", "hi"):
        if c not in ev:
            ev[c] = np.nan
    hf = _read("hmasr_factors.csv")
    fh = dict(_HMASR)
    if hf is not None:
        for r in hf.itertuples():
            pix = getattr(r, "f_winter_pixel", np.nan)
            fh[r.glacier] = (float(r.f_winter), float(pix) if np.isfinite(pix) else float(r.f_winter))
    zr = _read("glacier_z.csv")
    gz = dict(_ZR) if zr is None else {**_ZR, **{r.glacier: (r.z_min, r.z_max) for r in zr.itertuples()}}
    return ev, fh, gz


EV, HMASR_F, GLACIER_Z = load_evidence()


def use_evidence(ev, hmasr=None, zr=None):
    """use evidence held in memory (the notebook) instead of the csv files; hmasr: glacier -> (area, pixel) factor,
    zr: glacier -> (z_min, z_max)."""
    global EV, HMASR_F, GLACIER_Z
    EV = ev.copy()
    for c in ("se", "n_years", "lo", "hi"):
        if c not in EV:
            EV[c] = np.nan
    if hmasr is not None:
        HMASR_F = {**HMASR_F, **hmasr}
    if zr is not None:
        GLACIER_Z = {**GLACIER_Z, **zr}
    _clear()


def reload(evidence_dir=None):
    global EV, HMASR_F, GLACIER_Z, EVIDENCE_DIR
    if evidence_dir:
        EVIDENCE_DIR = evidence_dir
    EV, HMASR_F, GLACIER_Z = load_evidence()
    _clear()


def _s(p, v):
    return np.log(v) if p in LOG else v


def _lin(p, v):
    return np.exp(v) if p in LOG else v


def _bounds(p):
    if BOUNDS.get(p) is None:
        return -np.inf, np.inf
    lo, hi = BOUNDS[p]
    return float(_s(p, lo)), float(_s(p, hi))


def _tn(mu, sd, lo, hi):
    return ("tnorm", float(mu), float(max(sd, 1e-9)), float(lo), float(hi))


# ------------------------------------------------------------------------------------------- the evidence table
def site_table(p):
    """one row per value, sampling units: site, glacier (own glacier or ''), tier, y, source.
    Tier 1: one value per glacier (mean of its stations). Tiers 2-3: both ends of the published range."""
    q, season = HIER[p]
    rows = []
    e = EV[(EV.quantity == q) & (EV.season == season)].copy()
    if ON_GLACIER_ONLY and q in ("bias_T2", "ws_factor", "bias_LWin"):
        e = e[e.surface == "on"]
    e = e[np.isfinite(e.value.astype(float))]
    for g, d in e.groupby("glacier"):
        rows.append(dict(site=g, glacier=g, tier=1, y=float(d.value.astype(float).mean()),
                         source="our stations: " + ", ".join(sorted(d.station))))
    own_t1 = {x["glacier"] for x in rows}
    for r in LIT_MEAN.get(p, []):
        own = r.get("own", "")
        for end in sorted({r["lo"], r["hi"]}):
            rows.append(dict(site=r["site"], glacier="" if own in own_t1 else own, tier=r["tier"],
                             y=float(_s(p, end)), source=r["source"]))
    return pd.DataFrame(rows, columns=["site", "glacier", "tier", "y", "source"])


def hierarchical(p):
    """pooled prior of a forcing correction: flat over the range of all usable values (our stations and the published
    HMA comparisons, each equally plausible), normal tails of width sigma outside it, truncated at the bounds."""
    T = site_table(p)
    lo, hi = _bounds(p)
    sig = SIGMA_LIT[p]
    use = T[T.tier <= POOL_TIERS] if len(T) else T
    if use.empty:
        vmin = vmax = 0.0
    else:
        vmin, vmax = float(use.y.min()), float(use.y.max())
    if not np.isfinite(lo):
        lo, hi = vmin - TAIL_BOUND_SIGMAS * sig, vmax + TAIL_BOUND_SIGMAS * sig
    if len(T):
        lo, hi = min(lo, T.y.min()), max(hi, T.y.max())      # every usable value lies inside the bounds
    half = 0.5 * (vmax - vmin)
    return dict(mu=0.5 * (vmin + vmax), vmin=vmin, vmax=vmax, half_range=half, sigma=sig,
                sigma_own=max(half, sig), lo=lo, hi=hi, k=int(use.site.nunique()) if len(use) else 0, table=T,
                sigma_from="literature" if len(use) else "literature (no values)")


_H = {}


def _h(p):
    if p not in _H:
        _H[p] = hierarchical(p)
    return _H[p]


def _clear():
    _H.clear()


def pooled_prior(p):
    h = _h(p)
    return ("plat", h["vmin"], h["vmax"], h["sigma"], h["lo"], h["hi"])


def own_mean(p, glacier):
    """the glacier's own value (its stations; or a published value from the same glacier); None if it has none."""
    if glacier in OWN_EXCLUDE.get(p, []):
        return None, None
    T = _h(p)["table"]
    r = T[(T.glacier == glacier) & (T.tier == 1)]
    if r.empty:
        r = T[T.glacier == glacier]                  # published value from the same glacier: centre of its range
    if r.empty:
        return None, None
    return 0.5 * (float(r.y.min()) + float(r.y.max())), 1.0


def own_prior(p, glacier, return_weight=False):
    m, w = own_mean(p, glacier)
    if m is None:
        return (None, 0.0) if return_weight else None
    h = _h(p)
    spec = _tn(m, h["sigma_own"], h["lo"], h["hi"])     # round 1: wide (option b), the other stations stay within 1 sd
    return (spec, w) if return_weight else spec


def winter_prior(glacier):
    fa, fp = HMASR_F[glacier]
    la, lp = np.log(fa), np.log(fp)
    mu, sd = 0.5 * (la + lp), float(np.sqrt(HMASR_SIGMA_LN ** 2 + (0.5 * (la - lp)) ** 2))
    lo, hi = _bounds("rrr_factor_winter")
    return _tn(mu, sd, lo, hi)


def albedo_values(p):
    return dict(LIT_VALUES[p])


def predictive_factor(n, q=0.95):
    """how much wider than the sample SD the spread of the NEXT value is, when mean and SD come from n values: the
    90 % prediction interval of a normal sample, mean +- t(0.95, n-1) SD sqrt(1 + 1/n), expressed as the sigma of a
    normal with the same 90 % interval (z 1.645). n = 5: 1.42; n = 10: 1.17; large n: 1."""
    return float(stats.t.ppf(q, n - 1) * np.sqrt(1 + 1 / n) / stats.norm.ppf(q))


def literature_prior(p):
    """albedo parameters (same rule for all): mu = mean of the HMA values (LIT_VALUES; all values for LIT_CENTRE_ALL),
    sigma = SD of all values (HMA and LIT_WIDEN) x predictive_factor(n) -- the spread expected for a glacier not yet
    in the literature -- at least ALB_SIGMA_MIN, truncated at BOUNDS."""
    v = np.array(list(albedo_values(p).values()), dtype=float)
    w = np.concatenate([v, np.array(list(LIT_WIDEN.get(p, {}).values()), dtype=float)])
    lo, hi = _bounds(p)
    mu = float(w.mean() if p in LIT_CENTRE_ALL else v.mean())
    sd = float(w.std(ddof=1)) * predictive_factor(len(w))
    return _tn(mu, max(sd, ALB_SIGMA_MIN.get(p, 0.0)), lo, hi)


def glacier_z(glacier, forcing=None):
    if forcing and os.path.exists(forcing):
        import xarray as xr
        with xr.open_dataset(forcing) as ds:
            h = ds["HGT"].values.ravel().astype(float)
            n = np.asarray(ds["N_Points"].values) if "N_Points" in ds else np.ones_like(ds["HGT"].values)
            n = (n.mean(axis=0) if n.ndim == ds["HGT"].ndim + 1 else n).ravel()
            on = np.isfinite(h) & (n > 0)
            return float(h[on].min()), float(h[on].max())
    return GLACIER_Z[glacier]


def parameters():
    P = ["rrr_factor_summer", "alb_snow", "alb_firn", "albedo_depth"]
    P += ["bias_LWin_summer", "bias_LWin_winter"] if LW_SPLIT else ["bias_LWin"]
    P += ["ws_factor", "t_wet", "rrr_factor_winter"]
    P += ["bias_T2_summer", "bias_T2_winter"] if T2_SPLIT else ["bias_T2"]
    if SAMPLE_T_K:
        P.append("t_star_K")
    if PRECIP_PROFILE:
        P += ["precip_lapse_rate", "precip_peak_elevation"]
    return P


def prior(p, glacier, forcing=None, use_own=True):
    """prior of parameter p at a glacier (sampling space). use_own=False: as if the glacier had no station."""
    if p in HIER:
        o = own_prior(p, glacier) if use_own else None
        return o if o is not None else pooled_prior(p)
    if p == "rrr_factor_winter":
        return winter_prior(glacier)
    if p in LIT_VALUES:
        return literature_prior(p)
    if p == "precip_lapse_rate":
        return ("unif", 0.0, LAPSE_MAX)
    if p == "precip_peak_elevation":
        z0, z1 = glacier_z(glacier, forcing)
        return ("unif", float(round(z0 - PEAK_MARGIN_M)), float(round(z1 + PEAK_MARGIN_M)))
    raise KeyError(p)


def basis(p, glacier):
    if p in HIER:
        spec, w = own_prior(p, glacier, return_weight=True)
        h = _h(p)
        sig = f"sigma from {h['sigma_from']}"
        if spec is None:
            return f"pooled (range of {h['k']} sites); {sig}"
        src = h["table"].set_index("site").source.get(glacier, "") if glacier in set(h["table"].site) else \
            h["table"][h["table"].glacier == glacier].source.iloc[0]
        return f"own value ({src}); {sig}"
    return {"rrr_factor_winter": "HMA_SR_D (glacier)", "precip_lapse_rate": "uniform",
            "precip_peak_elevation": "uniform (glacier)"}.get(p, "literature")


def build_priors(glacier, forcing=None):
    """what cosipy_lhs-wide.py samples: the glacier's priors (own mean where it has evidence, else pooled)."""
    return build_inference_priors(glacier, forcing, use_own=True)


def build_inference_priors(glacier, forcing=None, use_own=True):
    return {p: prior(p, glacier, forcing, use_own) for p in parameters()}


# ---------------------------------------------------------------------------------------------- distributions
class _Plateau:
    """flat between a and b, normal tails of width sd outside, truncated to [lo, hi]."""
    N = 20001

    def __init__(self, a, b, sd, lo, hi):
        self.a, self.b, self.sd, self.lo, self.hi = a, b, max(sd, 1e-9), lo, hi
        self.x = np.linspace(lo, hi, self.N)
        f = self._shape(self.x)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(self.x))])
        self.Z = c[-1]
        self.c = c / self.Z

    def _shape(self, x):
        d = np.maximum(0.0, np.maximum(self.a - x, x - self.b))
        return np.exp(-0.5 * (d / self.sd) ** 2)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where((x >= self.lo) & (x <= self.hi), self._shape(x) / self.Z, 0.0)

    def logpdf(self, x):
        with np.errstate(divide="ignore"):
            return np.log(self.pdf(x))

    def ppf(self, u):
        return np.interp(u, self.c, self.x)


def _dist(spec):
    if spec[0] == "unif":
        return stats.uniform(spec[1], spec[2] - spec[1])
    if spec[0] == "plat":
        return _Plateau(*spec[1:])
    _, m, sd, lo, hi = spec
    return stats.truncnorm((lo - m) / sd, (hi - m) / sd, loc=m, scale=sd)


def from_prior(u, spec):
    return _dist(spec).ppf(u)


def logpdf(x, spec):
    """log prior density in sampling space (for the MCMC / importance weights); -inf outside the bounds."""
    d = _dist(spec)
    w = ROBUST_WEIGHT if spec[0] in ("tnorm", "plat") else 0.0
    if w <= 0:
        return d.logpdf(x)
    lo, hi = spec[-2], spec[-1]
    flat = np.where((np.asarray(x) >= lo) & (np.asarray(x) <= hi), 1.0 / (hi - lo), 0.0)
    with np.errstate(divide="ignore"):
        return np.log((1 - w) * d.pdf(x) + w * flat)


def log_prior(glacier, row, forcing=None, use_own=True):
    """summed log prior of one parameter set (dict / Series in sampling space, as in the LHS master list)."""
    P = build_inference_priors(glacier, forcing, use_own)
    return float(sum(logpdf(row[p], s) for p, s in P.items() if p in row))


def design_box(p, glacier, forcing=None):
    spec = prior(p, glacier, forcing)
    return (spec[1], spec[2]) if spec[0] == "unif" else (spec[-2], spec[-1])


# ------------------------------------------------------------------------------------------------------ tables
def describe(p, spec):
    if spec[0] == "unif":
        return f"U({_lin(p, spec[1]):.4g}, {_lin(p, spec[2]):.4g})"
    if spec[0] == "plat":
        _, a, b, sd, lo, hi = spec
        return (f"flat {_lin(p, a):.3g}-{_lin(p, b):.3g}, tails sd {sd:.3g}{' (ln)' if p in LOG else ''}, "
                f"on [{_lin(p, lo):.3g}, {_lin(p, hi):.3g}]")
    _, m, sd, lo, hi = spec
    if p in LOG:
        return f"logN(ln {np.exp(m):.3g}, {sd:.3g}) on [{np.exp(lo):.3g}, {np.exp(hi):.3g}]"
    return f"N({m:.3g}, {sd:.3g}) on [{lo:.3g}, {hi:.3g}]"


def hierarchical_table():
    rows = []
    for p in HIER:
        h = _h(p)
        T = h["table"]
        n = lambda t: int(T[T.tier == t].site.nunique()) if len(T) else 0
        rows.append(dict(parameter=p, sites=h["k"], tier1=n(1), tier2=n(2), tier3_check=n(3), vmin=h["vmin"],
                         vmax=h["vmax"], mu=h["mu"], half_range=h["half_range"], sigma_lit=SIGMA_LIT[p],
                         sigma=h["sigma"], sigma_own=h["sigma_own"], lo=h["lo"], hi=h["hi"], space="ln" if p in LOG else "linear"))
    return pd.DataFrame(rows)


def site_tables():
    return pd.concat([_h(p)["table"].assign(parameter=p) for p in HIER], ignore_index=True)


def table(glacier, forcing=None):
    rows = []
    for p, spec in build_inference_priors(glacier, forcing).items():
        d = _dist(spec)
        rows.append({"parameter": p, "prior": describe(p, spec), "5 %": _lin(p, d.ppf(0.05)),
                     "median": _lin(p, d.ppf(0.5)), "95 %": _lin(p, d.ppf(0.95)), "basis": basis(p, glacier)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------- plots
def plot_priors(glaciers=None, forcing=None, out=None, dpi=300):
    """one panel per parameter: pooled prior (grey), glaciers with own means (colours), site values (triangles:
    black = our stations, open = literature), literature values of the albedo parameters (red)."""
    import matplotlib.pyplot as plt
    glaciers = glaciers or GLACIERS
    ps = [p for p in parameters() if p not in ("precip_peak_elevation",)]
    nc = 4
    fig, axes = plt.subplots(int(np.ceil(len(ps) / nc)), nc, figsize=(4.2 * nc, 3.0 * np.ceil(len(ps) / nc)))
    for a, p in zip(axes.ravel(), ps):
        specs = [prior(p, g, use_own=False) for g in glaciers] + [prior(p, g) for g in glaciers]
        lo = min(s[1] if s[0] == "unif" else s[-2] for s in specs)
        hi = max(s[2] if s[0] == "unif" else s[-1] for s in specs)
        x = np.linspace(lo, hi, 500)
        X = _lin(p, x)
        if p == "rrr_factor_winter":
            for k, g in enumerate(glaciers):
                a.plot(X, np.exp(logpdf(x, winter_prior(g))), lw=1.2, c=plt.get_cmap("tab10")(k % 10), label=g)
        else:
            a.plot(X, np.exp(logpdf(x, prior(p, glaciers[0], use_own=False))), c="0.3", lw=2,
                   label="pooled / common")
        if p in HIER:
            for k, g in enumerate(glaciers):
                o = own_prior(p, g)
                if o is not None:
                    a.plot(X, np.exp(logpdf(x, o)), lw=1.2, c=plt.get_cmap("tab10")(k % 10), label=g)
            T = _h(p)["table"]
            t1, tl = T[T.tier == 1], T[T.tier > 1]
            a.plot(_lin(p, t1.y), np.zeros(len(t1)), "kv", ms=6, clip_on=False)
            a.plot(_lin(p, tl.y), np.zeros(len(tl)), "v", mfc="white", mec="k", ms=6, clip_on=False)
        if p in LIT_VALUES:
            for v in albedo_values(p).values():
                a.axvline(v, c="#c1440e", lw=0.8, alpha=0.6)
        if p in LOG:
            from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
            a.set_xscale("log")
            a.xaxis.set_major_locator(FixedLocator([0.1, 0.25, 0.5, 1, 2, 4, 8]))
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.xaxis.set_minor_formatter(NullFormatter())
        a.set_title(p, fontsize=10); a.set_yticks([])
    for a in axes.ravel()[len(ps):]:
        a.axis("off")
    axes.ravel()[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Priors v12: grey = pooled (glacier without own evidence) or common; colours = own mean, same sigma; "
                 "triangles: filled = our stations, open = literature; red = literature albedo values", fontsize=10)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig
