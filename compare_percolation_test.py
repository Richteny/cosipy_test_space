"""
Compare the percolation / superimposed-ice variants on the 8 test runs.

Before: per variant, the summary of its output (create_summary_lhs_alloutputs.py with the command line, see the
runbook), giving {BASE}/Dongkemadi_LHS-perc_<variant>_filled_params.csv and _summary/. Round 1 ("R1") is read
from the wide-LHS files.

Per run and variant: MB, albedo RMSE and spring bias, summer (JJA) area classes at both passes
(sar_model_dryness.classes), and the SAR metrics of sar_wsla.py. Needs sar_wsla.py, sar_model_dryness.py and
metric_information.py in the same folder (their settings at the top are used: WET_VAR, SAR_GLOB, ALB_OBS ...).

    python compare_percolation_test.py
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

import metric_information as MI
import sar_model_dryness as SD
import sar_wsla as SW

BASE = "/data/scratch/richteny/thesis/cosipy_test_space"
G = "Dongkemadi"
SETS = {"R1": "wide", "A_base": "perc_A_base", "B_march": "perc_B_march", "C_nosi": "perc_C_nosi",
        "D_march_nosi": "perc_D_march_nosi"}
RUNS = [247, 341, 104, 412, 368, 172, 444, 128]
GROUP = {247: "wet", 341: "wet", 104: "wet", 412: "dry", 368: "dry", 172: "dry", 444: "nomelt", 128: "nomelt"}
OUT = f"{BASE}/{G}_percolation_test"
SAR_KEEP = ["sar_bias_desc", "sar_bias_asc", "sar_cat_agree_desc", "sar_cat_agree_asc",
            "sar_onset_bias_desc", "sar_onset_bias_asc", "sar_meltdays_bias_desc", "sar_meltdays_bias_asc"]


def main():
    obs_alb = MI.obs_albedo()
    S_obs = SW.load_obs()
    obs = SW.obs_acquisitions(S_obs)
    for p in ("desc", "asc"):
        jf = [o["F"] for (d, pp), o in obs.items() if pp == p and d.month in (1, 2) and np.isfinite(o["F"])]
        SW.F_DRY[p] = float(np.quantile(jf, SW.DRY_QUANTILE)) if len(jf) >= 3 else 0.05
    obs = SW.obs_acquisitions(S_obs)
    rows = []
    for v, tag in SETS.items():
        csv = f"{BASE}/{G}_LHS-{tag}_filled_params.csv"
        sdir = f"{BASE}/{G}_LHS-{tag}_summary"
        if not os.path.exists(csv):
            print(f"{v}: {csv} missing -- skipped")
            continue
        D = pd.read_csv(csv, index_col=0)
        if "global_id" in D:
            D = D.set_index("global_id")
        D = D.loc[[r for r in RUNS if r in D.index]]
        A = MI.albedo_metrics(D, obs_alb)
        files = {}
        for f in glob.glob(os.path.join(sdir, "*.nc")):
            with xr.open_dataset(f) as S:
                r = int(S.run.values[0])
            if r in RUNS:
                files[r] = f
        for r in D.index:
            if r not in files or not np.isfinite(D.at[r, "mb"]):
                continue
            with xr.open_dataset(files[r]) as S:
                S = S.isel(run=0).load()
            rec = dict(variant=v, run=r, group=GROUP[r], mb=D.at[r, "mb"],
                       alb_rmse=A.at[r, "alb_rmse"], alb_MAM_bias=A.at[r, "alb_MAM_bias"])
            rec.update(SD.classes(S))
            m = SW.run_metrics(SW.model_acquisitions(S, obs))
            rec.update({k: m.get(k, np.nan) for k in SAR_KEEP})
            rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["mb", "desc_wet", "asc_wet", "desc_snow_dry_melt", "alb_rmse", "alb_MAM_bias",
            "sar_meltdays_bias_desc", "sar_meltdays_bias_asc", "sar_onset_bias_desc", "sar_cat_agree_desc"]
    print("\nPer run (rows) and variant:")
    print(R.set_index(["group", "run", "variant"])[cols].sort_index().round(3).to_string())
    print("\nMean per variant and group:")
    print(R.groupby(["variant", "group"])[cols].mean().round(3).to_string())
    if {"R1", "A_base"} <= set(R.variant):
        d = R.pivot(index="run", columns="variant", values="mb")
        print("\nReproducibility (A_base - R1, MB):", (d["A_base"] - d["R1"]).abs().max().round(5), "m w.e. max")


if __name__ == "__main__":
    main()
