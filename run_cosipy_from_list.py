"""
Run COSIPY for every parameter set in a CSV list (test runs, narrow rounds, posterior draws, validation).
One row = one COSIPY run.

Usage (from the repo root, where config.toml / constants.toml are):
    python -u run_cosipy_from_list.py <chunk_id> [list.csv]

    chunk_id   0 .. NUM_CHUNKS-1 (NUM_CHUNKS = 1: just 0)
    list.csv   optional; overrides LIST_CSV below

Same entry point and keywords as cosipy_lhs-wide.py (COSIPY.main, KWARG), so a list row reproduces a wide run
exactly when it has the same values. Lists are in LINEAR units (as written by B_05); LOG_COLS for lists in log space.

Per run
    * passes every list column that is in KWARG and not empty in that row to COSIPY.main; a column that is missing
      or empty in a row falls back to constants.toml (e.g. t_star_dry only in the row that tests it)
    * count = ID_OFFSET + id -> output *_num{ID_OFFSET + id + 1}.nc
    * moves the finished output into OUTPUT_DIR/<RUN_TAG>/ (RUN_TAG = list file name), so lists never mix
    * appends a line to <RUN_TAG>/manifest_chunk<k>.csv: id, variant, file, status, parameters, and the
      constants.toml values in WATCH_CONSTANTS (proof of which setting a run had, e.g. albedo_superimposed_ice)
Safety
    * runs already in <RUN_TAG>/ (and large enough) are skipped -> restartable
    * stops before running if a *_num<id>.nc from ANOTHER list sits in OUTPUT_DIR (COSIPY would overwrite it)
"""

import gc
import glob
import os
import shutil
import sys
import time
from contextlib import nullcontext

import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================
GLACIER = "Dongkemadi"
LIST_CSV = f"./{GLACIER}_test-runs_list.csv"     # default list; the 2nd argument overrides it
RUN_TAG = None              # output subfolder; None = name of the list file without .csv

NUM_CHUNKS = 1              # parallel processes over the list (1 = everything in one process)
# COSIPY writes to <repo>/data/output (as in cosipy_lhs-wide.py)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "output")
MIN_SIZE_MB = 600           # a complete output is ~1.4 GB; smaller files are crashed runs
RESTART_EVERY = 25          # restart the dask workers after n runs (memory)
DRY_RUN = False             # True: only print what would be run

ID_COL = "global_id"        # list column with the run id (None = row number)
ID_OFFSET = 100_000         # file number = ID_OFFSET + id + 1; far from the wide LHS (1-1000)

# list column -> keyword of COSIPY.main (= KWARG of cosipy_lhs-wide.py + main() arguments that are no LHS parameter)
KWARG = {"rrr_factor_summer": "rrr_factor_summer", "rrr_factor_winter": "rrr_factor_winter", "ws_factor": "WS_factor",
         "alb_snow": "alb_snow", "alb_firn": "alb_firn", "albedo_depth": "albedo_depth", "t_wet": "t_wet",
         "t_star_K": "t_K", "bias_T2": "bias_T2", "bias_T2_summer": "bias_T2_summer",
         "bias_T2_winter": "bias_T2_winter", "bias_LWin": "bias_LWIN", "bias_LWin_summer": "bias_LWin_summer",
         "bias_LWin_winter": "bias_LWin_winter", "precip_lapse_rate": "lr_RRR",
         "precip_peak_elevation": "precip_peak_elevation",
         "t_star_dry": "t_dry", "alb_ice": "alb_ice", "alb_ice_dry": "alb_ice_dry", "ice_wet_window_h": "ice_wet_window_h",
         "albedo_superimposed_ice": "albedo_superimposed_ice", "albedo_refresh_swe": "albedo_refresh_swe",
         "center_snow_transfer_function": "center_snow_transfer_function",   # phase offset on Ding T0 [K], < 0 = more rain
         "roughness_fresh_snow": "roughness_fresh_snow"}                     # mm, opt_dict[8] (Moelg12 roughness)
LOG_COLS = []               # list columns stored in log space (exp() applied); [] = all linear (B_05 lists)
POSITIVE = ["rrr_factor_summer", "rrr_factor_winter", "ws_factor", "albedo_depth", "t_wet", "t_star_dry"]
WATCH_CONSTANTS = ["albedo_ice", "albedo_ice_dry", "ice_wet_window_h", "albedo_superimposed_ice", "superimposed_ice", "t_star_dry", "minimum_snowfall",
                   "albedo_refresh_swe", "preferential_percolation_method", "slush_storage",
                   "fresh_snow_density_method", "drift_compaction"]
# list column "constants": the constants.toml switches this list needs (e.g. "slush_storage=true"); the run stops
# before the first run if constants.toml differs (one constants.toml per list, edited between lists)
# ============================================================================


def cosipy_files(folder, cosipy_id):
    return glob.glob(os.path.join(folder, f"*_num{cosipy_id}.nc"))


def complete_file(folder, cosipy_id):
    for f in cosipy_files(folder, cosipy_id):
        if os.path.getsize(f) / 1e6 >= MIN_SIZE_MB:
            return f
    return None


def load_list(path):
    lst = pd.read_csv(path)
    used = [c for c in KWARG if c in lst.columns]
    ignored = [c for c in lst.columns if c not in KWARG and c not in (ID_COL, "variant", "exploration", "constants")]
    if ignored:
        print(f"columns not passed to COSIPY (no keyword): {ignored}")
    if not ("bias_T2" in used or {"bias_T2_summer", "bias_T2_winter"} <= set(used)):
        print("WARNING: no bias_T2 / seasonal pair in the list -> constants.toml values")
    if ID_COL is None or ID_COL not in lst.columns:
        lst["_id"] = np.arange(len(lst))
    else:
        lst["_id"] = lst[ID_COL].astype(int)
    if lst["_id"].duplicated().any():
        sys.exit(f"ids are not unique in {path}")
    for c in LOG_COLS:
        lst[c] = np.exp(lst[c])
    bad = [c for c in POSITIVE if c in lst.columns and (lst[c].dropna() <= 0).any()]
    if bad:
        sys.exit(f"non-positive values in {bad} -- are these columns in log space? (set LOG_COLS)")
    return lst, used


def row_kwargs(row, used):
    """keywords of this row; empty cells are left out (-> constants.toml)"""
    return {KWARG[c]: float(row[c]) for c in used if pd.notna(row[c])}


def watched_constants():
    from cosipy.constants import Constants
    return {c: getattr(Constants, c, "n/a") for c in WATCH_CONSTANTS}


def check_constants(lst):
    """stop if constants.toml does not have the switches the list asks for (column "constants": "a=x;b=y")"""
    if "constants" not in lst.columns:
        return
    from cosipy.constants import Constants
    want = {}
    for spec in lst["constants"].dropna().unique():
        for item in str(spec).split(";"):
            if "=" in item:
                k, v = (x.strip() for x in item.split("=", 1))
                want[k] = v
    bad = []
    for k, v in want.items():
        have = getattr(Constants, k, None)
        if isinstance(have, bool):
            same = have == (v.lower() == "true")
        else:
            try:
                same = np.isclose(float(have), float(v))
            except (TypeError, ValueError):
                same = str(have) == v
        if not same:
            bad.append(f"{k}: list wants {v}, constants.toml has {have}")
    if bad:
        sys.exit("constants.toml does not match this list:\n  " + "\n  ".join(bad))
    print("constants.toml matches the list:", want)


def append_manifest(path, rec):
    pd.DataFrame([rec]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(f"Usage: python run_cosipy_from_list.py <chunk_id 0..{NUM_CHUNKS - 1}> [list.csv]")
    try:
        chunk_id = int(sys.argv[1])
        assert 0 <= chunk_id < NUM_CHUNKS
    except (ValueError, AssertionError):
        sys.exit(f"chunk_id must be between 0 and {NUM_CHUNKS - 1}")
    list_csv = sys.argv[2] if len(sys.argv) > 2 else LIST_CSV
    if not os.path.exists(list_csv):
        sys.exit(f"list not found: {list_csv}")
    tag = RUN_TAG or os.path.splitext(os.path.basename(list_csv))[0]
    target_dir = os.path.join(OUTPUT_DIR, tag)
    os.makedirs(target_dir, exist_ok=True)
    manifest = os.path.join(target_dir, f"manifest_chunk{chunk_id}.csv")

    lst, used = load_list(list_csv)
    check_constants(lst)
    shutil.copy(list_csv, os.path.join(target_dir, f"list_{tag}.csv"))      # provenance
    chunk = lst.iloc[np.array_split(np.arange(len(lst)), NUM_CHUNKS)[chunk_id]]
    print(f"--- {tag}: chunk {chunk_id + 1}/{NUM_CHUNKS}, {len(chunk)} of {len(lst)} runs ---")
    print(f"list: {list_csv}\noutput: {target_dir}")
    for _, r in chunk.iterrows():
        kw = row_kwargs(r, used)
        print(f"  id {int(r['_id'])}  {r.get('variant', '')}: " + ", ".join(f"{k}={v:.4g}" for k, v in kw.items()))

    # collision check: files with our numbers in OUTPUT_DIR that belong to another list
    ids = ID_OFFSET + chunk["_id"].values
    known = set()
    for m in glob.glob(os.path.join(target_dir, "manifest_chunk*.csv")):
        known |= set(pd.read_csv(m)["run_id"].astype(int))
    clash = [int(i) for i in ids if cosipy_files(OUTPUT_DIR, i + 1) and int(i) not in known]
    if clash:
        sys.exit(f"{len(clash)} files *_num<id>.nc in {OUTPUT_DIR} do not belong to this list (e.g. _num{clash[0] + 1}"
                 f".nc); COSIPY would overwrite them. Move them away or choose another ID_OFFSET.")

    from cosipy.config import Config
    from cosipy.constants import Constants
    Config()
    Constants()
    consts = watched_constants()
    print("\nconstants.toml now: " + ", ".join(f"{k}={v}" for k, v in consts.items()))

    if DRY_RUN:
        todo = [i for i in ids if not complete_file(target_dir, i + 1)]
        print(f"\nDRY_RUN: {len(todo)} runs to do, {len(ids) - len(todo)} already complete.")
        sys.exit(0)

    from distributed import Client
    try:                                   # same entry point as cosipy_lhs-wide.py
        from COSIPY import main as runcosipy, make_cluster
    except ImportError:
        from COSIPY import main as runcosipy
        make_cluster = None

    n_ok = n_fail = n_skip = 0
    with (make_cluster() if make_cluster is not None else nullcontext(None)) as cluster:
        for n, (_, row) in enumerate(chunk.iterrows()):
            run_id = ID_OFFSET + int(row["_id"])
            cosipy_id = run_id + 1
            base = {"run_id": run_id, "list_id": int(row["_id"]), "variant": row.get("variant", "")}
            if complete_file(target_dir, cosipy_id):
                n_skip += 1
                print(f"[run {run_id}] already done -- skipped")
                continue
            left = complete_file(OUTPUT_DIR, cosipy_id)          # finished earlier but not moved
            if left and run_id in known:
                shutil.move(left, os.path.join(target_dir, os.path.basename(left)))
                n_skip += 1
                print(f"[run {run_id}] found finished output, moved -- skipped")
                continue

            kw = row_kwargs(row, used)
            print(f"\n[run {run_id}]  ({n + 1}/{len(chunk)})  {base['variant']}")
            append_manifest(manifest, {**base, "status": "started", "file": "", "minutes": 0.0, **kw, **consts})
            known.add(run_id)
            t0 = time.time()
            try:
                runcosipy(**kw, count=run_id)
                out = complete_file(OUTPUT_DIR, cosipy_id)
                if out is None or os.path.getmtime(out) < t0 - 5:
                    raise RuntimeError(f"no complete output *_num{cosipy_id}.nc after the run")
                dest = os.path.join(target_dir, os.path.basename(out))
                shutil.move(out, dest)
                append_manifest(manifest, {**base, "status": "ok", "file": os.path.basename(dest),
                                           "minutes": round((time.time() - t0) / 60, 1), **kw, **consts})
                n_ok += 1
                print(f" -> run {run_id} done ({(time.time() - t0) / 60:.0f} min), {os.path.basename(dest)}")
            except Exception as e:
                append_manifest(manifest, {**base, "status": f"failed: {e}", "file": "",
                                           "minutes": round((time.time() - t0) / 60, 1), **kw, **consts})
                n_fail += 1
                print(f" -> run {run_id} FAILED: {e}")
            gc.collect()
            if cluster is not None and RESTART_EVERY and n_ok and n_ok % RESTART_EVERY == 0:
                try:
                    with Client(cluster) as client:
                        client.restart()
                    print(f"   [workers restarted after {n_ok} runs]")
                except Exception as e:
                    print(f"   [worker restart failed: {e}]")

    print(f"\n{tag}, chunk {chunk_id}: {n_ok} ok, {n_fail} failed, {n_skip} skipped. Manifest: {manifest}")
