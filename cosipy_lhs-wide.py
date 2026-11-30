"""
Wide LHS for ANY glacier, all calibrated parameters (v12: drawn from the glacier's own priors in
wide_lhs_priors.py; the same priors are written to the priors json for the emulator / MCMC).

    python cosipy_lhs-wide.py <chunk_id> [glacier]

    glacier   default: the first folder of input_netcdf in config.toml (e.g. "Dongkemadi/Dongkemadi_ERA5_...nc")
              -> the same config.toml can be reused; only input_netcdf (and the output folder) change per glacier

What it does
  * builds the priors of the glacier (wide_lhs_priors.build_priors; the elevation range for
    precip_peak_elevation is read from the forcing file COSIPY uses)
  * draws the master LHS (TOTAL_SIMULATIONS rows, SEED) in probability space -> every chunk gets the same list
  * writes <glacier>_LHS-wide-prior-master.csv and <glacier>_LHS-wide-priors.json (the specs, for provenance)
    once; later chunks / restarts CHECK that the regenerated list equals the stored one and stop if not
    (i.e. if you changed a tunable in the middle of a round)
  * runs COSIPY for the rows of this chunk; skips runs whose output already exists
Columns of the master list: sampling space (ln for rrr_factor_*, ws_factor), as before
(create_summary_lhs_alloutputs.py: LOG_COLS = ['rrr_factor_summer', 'rrr_factor_winter', 'ws_factor']).
Which parameters are sampled: the switches T2_SPLIT, LW_SPLIT, SAMPLE_T_K, PRECIP_PROFILE in wide_lhs_priors.py.
"""
import gc
import glob
import json
import os
import sys
from contextlib import nullcontext

import numpy as np
import pandas as pd
from scipy.stats import qmc
from distributed import Client
from cosipy.config import Config
from cosipy.constants import Constants

import wide_lhs_priors as WP

# make_cluster is optional: without it, COSIPY sets up its own cluster per run
try:
    from COSIPY import main as runcosipy, make_cluster
except ImportError:
    from COSIPY import main as runcosipy
    make_cluster = None

# --- 1. CONFIGURATION ---
TOTAL_SIMULATIONS = 1000
NUM_CHUNKS = 12
SEED = 11                 # all chunks regenerate the same list from this
# COSIPY writes to <repo>/data/output (data_path "./data/" relative to the job's chdir = the repo copy); the skip
# check must look in the same folder, so it is taken from this script's own repo (works in every copy)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "output")
# NOTE: the skip check (output_exists) goes by run number only. Move old wide-LHS output of this glacier out of
# OUTPUT_DIR before starting, or the new parameter sets with the same numbers are skipped as "done".
MIN_SIZE_MB = 600
RESTART_EVERY = 25
MASTER_DIR = "."          # where the master list and the priors json go

# design column -> keyword of COSIPY main(); LOG columns are exp()-ed before the call
KWARG = {"rrr_factor_summer": "rrr_factor_summer", "rrr_factor_winter": "rrr_factor_winter", "ws_factor": "WS_factor",
         "alb_snow": "alb_snow", "alb_firn": "alb_firn", "albedo_depth": "albedo_depth", "t_wet": "t_wet",
         "t_star_K": "t_K", "bias_T2": "bias_T2", "bias_T2_summer": "bias_T2_summer",
         "bias_T2_winter": "bias_T2_winter", "bias_LWin": "bias_LWIN", "bias_LWin_summer": "bias_LWin_summer",
         "bias_LWin_winter": "bias_LWin_winter", "precip_lapse_rate": "lr_RRR",
         "precip_peak_elevation": "precip_peak_elevation"}


def generate_lhs_params(priors, n_samples, seed):
    """Reproducible LHS drawn from the priors (stratified in probability space)."""
    u = qmc.LatinHypercube(d=len(priors), optimization="random-cd", seed=seed).random(n=n_samples)
    df = pd.DataFrame({p: WP.from_prior(u[:, j], spec) for j, (p, spec) in enumerate(priors.items())})
    df["global_id"] = range(n_samples)
    return df


def output_exists(global_id, outdir=OUTPUT_DIR, min_size_mb=MIN_SIZE_MB):
    """LHS_COSIPY counts from 1 -> the file ends in _num{global_id+1}.nc; small files are crashed runs."""
    for h in glob.glob(os.path.join(outdir, f"*_num{global_id + 1}.nc")):
        if os.path.getsize(h) / 1e6 >= min_size_mb:
            return h
    return None


def cosipy_kwargs(row):
    kw = {}
    for col, key in KWARG.items():
        if col in row.index:
            v = float(row[col])
            kw[key] = float(np.exp(v)) if col in WP.LOG else v
    return kw          # with the seasonal LWin pair, bias_LWIN stays at constants.toml (unused by COSIPY)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(f"Usage: python cosipy_lhs-wide.py <chunk_id 0..{NUM_CHUNKS - 1}> [glacier]")
    try:
        chunk_id = int(sys.argv[1])
        assert 0 <= chunk_id < NUM_CHUNKS
    except (ValueError, AssertionError):
        sys.exit(f"Chunk ID must be an integer between 0 and {NUM_CHUNKS - 1}")

    Config()
    Constants()
    forcing = os.path.join(Config.data_path, "input", Config.input_netcdf)
    glacier = sys.argv[2] if len(sys.argv) > 2 else Config.input_netcdf.replace("\\", "/").split("/")[0]
    if glacier not in WP.HMASR_F:
        sys.exit(f"unknown glacier '{glacier}' (known: {list(WP.HMASR_F)}); pass it as 2nd argument")
    if glacier not in os.path.basename(Config.input_netcdf):
        sys.exit(f"glacier '{glacier}' but config.toml input_netcdf = {Config.input_netcdf} -- wrong config?")
    print(f"--- {glacier}: chunk {chunk_id + 1}/{NUM_CHUNKS}, forcing {forcing} ---")

    # A. priors and the master list (identical in every chunk)
    priors = WP.build_priors(glacier, forcing)
    print(WP.table(glacier, forcing).round(4).to_string(index=False))
    df_master = generate_lhs_params(priors, TOTAL_SIMULATIONS, SEED)
    master_csv = os.path.join(MASTER_DIR, f"{glacier}_LHS-wide-prior-master.csv")
    priors_json = os.path.join(MASTER_DIR, f"{glacier}_LHS-wide-priors.json")
    if os.path.exists(master_csv):
        old = pd.read_csv(master_csv)
        old = old.drop(columns=[c for c in old.columns if c.startswith("Unnamed")])
        same = list(old.columns) == list(df_master.columns) and len(old) == len(df_master) and \
            np.allclose(old[df_master.columns].values, df_master.values, rtol=0, atol=1e-9)
        if not same:
            sys.exit(f"{master_csv} exists and differs from the list the current priors give (tunables changed "
                     "during the round?). Finish the round with the old settings, or move the old list AND its "
                     "output away before starting a new round.")
    else:
        df_master.to_csv(master_csv, index=False)
        json.dump({"glacier": glacier, "seed": SEED, "n": TOTAL_SIMULATIONS, "forcing": forcing,
                   "wide_lhs_priors": getattr(WP, "VERSION", "?"), "log_columns": sorted(WP.LOG),
                   "design": "LHS drawn from the glacier's own priors (= inference priors)",
                   "inference_priors": {p: list(s) for p, s in priors.items()},
                   "inference_priors_pooled_only": {p: list(s) for p, s in
                                                    WP.build_inference_priors(glacier, forcing, use_own=False).items()},
                   "basis": {p: WP.basis(p, glacier) for p in priors},
                   "hierarchical": WP.hierarchical_table().to_dict(orient="records")},
                  open(priors_json, "w"), indent=1, default=float)
        print(f"written: {master_csv}, {priors_json}")

    # B. this chunk
    chunk = df_master.iloc[np.array_split(np.arange(TOTAL_SIMULATIONS), NUM_CHUNKS)[chunk_id]]
    print(f"Processing Simulations: Global ID {chunk.global_id.min()} to {chunk.global_id.max()} ({len(chunk)} runs)")

    n_ok, n_fail, failed_ids = 0, 0, []
    if make_cluster is None:
        print("make_cluster not available -- COSIPY handles the cluster itself for each run")
    with (make_cluster() if make_cluster is not None else nullcontext(None)) as cluster:
        for n, (_, row) in enumerate(chunk.iterrows()):
            global_id = int(row["global_id"])
            print(f"\n[Global Sim ID: {global_id}]  ({n + 1}/{len(chunk)})")
            existing = output_exists(global_id)
            if existing is not None:
                print(f"Global Sim ID: {global_id} skipped ({os.path.basename(existing)})")
                continue
            try:
                runcosipy(**cosipy_kwargs(row), count=global_id)       # count: output file number
                n_ok += 1
                print(f" -> Sim {global_id} finished.")
            except Exception as e:
                n_fail += 1
                failed_ids.append(global_id)
                print(f" -> Sim {global_id} FAILED: {e}")
            gc.collect()
            if cluster is not None and RESTART_EVERY and (n + 1) % RESTART_EVERY == 0 and (n + 1) < len(chunk):
                try:
                    with Client(cluster) as client:
                        client.restart()
                    print(f"   [workers restarted after {n + 1} runs]")
                except Exception as e:
                    print(f"   [worker restart failed: {e}]")

    print(f"\nChunk {chunk_id} complete: {n_ok} ok, {n_fail} failed {failed_ids if failed_ids else ''}")
