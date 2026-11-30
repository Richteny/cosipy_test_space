#!/bin/bash -l
#SBATCH --job-name="t2c_srfoff"
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --mem=32G
#SBATCH --chdir=/data/scratch/richteny/thesis/cosipy_test_space/
#SBATCH --account=morsanat
#SBATCH --partition=compute
#SBATCH --output=t2c_srfoff-%j.out
#SBATCH --error=t2c_srfoff-%j.err
#
# Rebuilds the COSIPY forcing with --srf-variant off --kava on (K_AVA_PLAIN only) for the glaciers in
# glacier_config.txt; LUTs, --sw-starts, lat and tcart come from the same file as the SRF step.
# Output: next to the existing *_ERA5_1D20m_HORAYZON_1987_2024-terrprinz.nc, with suffix _NEW (old file untouched).
#
#   bash slurm_forcing_srfoff.sh                       -> submits one job per glacier (all except SKIP)
#   DRYRUN=1 bash slurm_forcing_srfoff.sh              -> only prints the calls
#   GLACIERS="abramov mera" bash slurm_forcing_srfoff.sh
#   (inside a job, G=<glacier> is set and only that glacier runs)

BASE=/data/scratch/richteny/thesis/cosipy_test_space
T2C=$BASE/cosipy/utilities/aws2cosipy/toposcale2cosipy.py
CONFIG=$BASE/cosipy/utilities/aws2cosipy/glacier_config.txt
STATIC=$BASE/data/static
INPUT=$BASE/data/input
SKIP="${SKIP:-dongkemadi bordu}"            # already rebuilt
BEGIN="${BEGIN:-1987-01-01}"                # same as Dongkemadi / Bordu; COSIPY takes its start from its config
END="${END:-2024-12-31}"
FLAGS="--lw-method topopyscale --lw-terrain prinz --lw-eps 0.98 --sw-cloud on --wind-profile hypsometric \
--precip-lr off --srf-variant off --kava on"
DRYRUN="${DRYRUN:-0}"

lut() {   # <Cap>_<tag>_HORAYZON-LUT_1D20m.nc, fallback <Cap><tag>_... (Halji outline years)
    local f=$STATIC/$1/${1}_${2}_HORAYZON-LUT_1D20m.nc
    [ ! -f "$f" ] && [ -f "$STATIC/$1/${1}${2}_HORAYZON-LUT_1D20m.nc" ] && f=$STATIC/$1/${1}${2}_HORAYZON-LUT_1D20m.nc
    echo "$f"
}

# ---- launcher: one job per glacier --------------------------------------------------------------------------------
if [ -z "$G" ]; then
    while read -r g cap lat lon baseline outlines rest; do
        [[ -z "$g" || "$g" == \#* ]] && continue
        [[ " $SKIP " == *" $g "* ]] && continue
        [ -n "$GLACIERS" ] && [[ " $GLACIERS " != *" $g "* ]] && continue
        if [ "$DRYRUN" = "1" ]; then
            G=$g DRYRUN=1 bash "$0"
        else
            sbatch --export=ALL,G=$g "$0"
        fi
    done < "$CONFIG"
    exit 0
fi

# ---- worker: one glacier --------------------------------------------------------------------------------------------
[ "$DRYRUN" != "1" ] && conda activate downscaling
line=$(awk -v g="$G" '$1 == g' "$CONFIG")
[ -z "$line" ] && { echo "!!! $G not in $CONFIG"; exit 1; }
read -r g cap lat lon baseline outlines rest <<< "$line"

luts=("$(lut "$cap" "$baseline")"); starts=()
if [ "$outlines" != "-" ]; then
    for yr in $(echo "$outlines" | tr ',' ' '); do luts+=("$(lut "$cap" "$yr")"); starts+=("$yr"); done
fi
srf=$STATIC/$cap/${cap}_combined_SRF_1D20m.nc

# write next to the existing forcing (folder names differ, e.g. UrumqiNo1, Abramov/Climate)
old=$(find "$INPUT" -name "*_ERA5_1D20m_HORAYZON_1987_2024-terrprinz.nc" -path "*${cap}*" 2>/dev/null | head -1)
if [ -n "$old" ]; then
    out=${old%.nc}_NEW.nc
else
    out=$INPUT/$cap/${cap}_ERA5_1D20m_HORAYZON_1987_2024-terrprinz_NEW.nc
    echo "  (no existing forcing found for $cap, writing to $out)"
fi

ok=1
for f in "$srf" "${luts[@]}"; do [ -f "$f" ] || { echo "!!! $cap: missing $f"; ok=0; }; done
sw_starts=(); [ ${#starts[@]} -gt 0 ] && sw_starts=(--sw-starts "${starts[@]}")
cmd=(python "$T2C" --glacier "$g" -o "$out" -s "$srf" --sw "${luts[@]}" "${sw_starts[@]}"
     -b "$BEGIN" -e "$END" --stationLat "$lat" --tcart "-$lon" $FLAGS)

echo "=== $cap (${#luts[@]} LUT(s): $baseline ${starts[*]})"
echo "${cmd[@]}"
[ "$DRYRUN" = "1" ] && { echo ""; exit 0; }
[ $ok -eq 0 ] && exit 1
mkdir -p "$(dirname "$out")"
"${cmd[@]}" && echo "FERTIG $cap -> $out"
