#!/bin/bash
# Copies the COSIPY repo into bckup_cos_v1 ... v5 (without the heavy data) and writes one Slurm script per copy.
# Copies 1-4 each run 3 chunks of the wide LHS (chunks 0-2, 3-5, 6-8, 9-11 = all 12 of NUM_CHUNKS); copy 5 is a
# spare (its sbatch_master.bat is adapted, but no LHS script is written for it).
#
#   bash setup_lhs_copies.sh            # copy + write the scripts (nothing is submitted)
#   bash setup_lhs_copies.sh submit     # the same, then sbatch the 4 LHS jobs
#
# Before running: in the SOURCE repo, config.toml / constants.toml must be set for the glacier (input_netcdf,
# tsl_data_file, output_internal with LW_COLUMN / WET_TOP_*, temperature_bottom), and cosipy_lhs-wide.py,
# wide_lhs_priors.py, prior_evidence_stations.csv, hmasr_factors.csv and glacier_z.csv must lie in the repo root.
set -euo pipefail

SRC=${SRC:-/data/scratch/richteny/thesis/cosipy_test_space}
BASE=${BASE:-/data/scratch/richteny/thesis}
N_COPIES=5
N_MASTERS=4          # copies that run the LHS
CHUNKS_PER_MASTER=3  # 4 x 3 = 12 = NUM_CHUNKS in cosipy_lhs-wide.py
CONDA_ENV=pymc_env

for f in cosipy_lhs-wide.py wide_lhs_priors.py prior_evidence_stations.csv hmasr_factors.csv glacier_z.csv; do
    [ -f "$SRC/$f" ] || { echo "missing in $SRC: $f"; exit 1; }
done
if grep -E '^output_internal' "$SRC/config.toml" | grep -q "LWC_00_10"; then
    echo "config.toml output_internal still lists LWC_00_10 (runs would fail at the end) -- fix it first"; exit 1
fi

GLACIER=$(grep -E '^input_netcdf' "$SRC/config.toml" | sed -E 's/.*"([^/"]+)\/.*/\1/')
echo "glacier from config.toml: $GLACIER"

for i in $(seq 1 $N_COPIES); do
    DST=$BASE/bckup_cos_v$i
    echo "== $DST"
    mkdir -p "$DST"
    # data/output and data/static: folder only; data/input: everything except HEF; old LHS lists / logs left out
    # (an old <glacier>_LHS-wide-prior-master.csv would make the script stop: "exists and differs");
    # .git (~370 MB of history) is left out too -- delete that line to copy it
    rsync -a \
        --exclude='/data/output/*' \
        --exclude='/data/static/*' \
        --exclude='/data/input/HEF/' \
        --exclude='/*_LHS-wide-prior-master.csv' \
        --exclude='/*_LHS-wide-priors.json' \
        --exclude='/*.out' --exclude='/*.err' --exclude='/*.output' \
        --exclude='/.git/' \
        "$SRC/" "$DST/"
    mkdir -p "$DST/data/output" "$DST/data/static" "$DST/data/restart"

    # sbatch_master.bat: every path of the source repo -> this copy (chdir and the python scripts)
    sed -i -e "s|^#SBATCH --chdir=.*|#SBATCH --chdir=$DST/|" \
           -e "s|\(python -u \)[^ ]*/\([^/ ]*\.py\)|\1$DST/\2|" "$DST/sbatch_master.bat"
    sed -i "s|^#SBATCH --job-name=.*|#SBATCH --job-name=\"cos_v$i\"|" "$DST/sbatch_master.bat"

    if [ "$i" -le "$N_MASTERS" ]; then
        first=$(( (i - 1) * CHUNKS_PER_MASTER ))
        last=$(( first + CHUNKS_PER_MASTER - 1 ))
        cat > "$DST/sbatch_lhs.bat" <<EOF
#!/bin/bash -l
#SBATCH --job-name="LHS_${GLACIER}_v$i"
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=20
#SBATCH --chdir=$DST/
#SBATCH --account=morsanat
#SBATCH --partition=compute
#SBATCH --output=LHS_v$i.out
#SBATCH --error=LHS_v$i.err
#SBATCH --exclude=node01,node02

echo "node \$SLURMD_NODENAME, cpus \$SLURM_CPUS_ON_NODE, repo $DST, chunks $first-$last"
conda activate $CONDA_ENV
for c in \$(seq $first $last); do
    python -u $DST/cosipy_lhs-wide.py \$c $GLACIER
done
EOF
        echo "   sbatch_lhs.bat: chunks $first-$last"
    fi
done

if [ "${1:-}" = "submit" ]; then
    for i in $(seq 1 $N_MASTERS); do
        (cd "$BASE/bckup_cos_v$i" && sbatch sbatch_lhs.bat)
    done
fi
