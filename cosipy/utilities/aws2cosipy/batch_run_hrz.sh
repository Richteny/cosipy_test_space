#!/bin/bash -l
#SBATCH --job-name="horayzon"
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --chdir=/data/scratch/richteny/thesis/cosipy_test_space/
#SBATCH --account=morsanat
#SBATCH --partition=compute
#SBATCH --output=horayzon-%j.out
#SBATCH --error=horayzon-%j.err
#   sbatch --export=ALL,G=Dongkemadi,TAGS="2007 2015 2017" slurm_horayzon.sh
#   sbatch --export=ALL,G=Bordu,TAGS="2011 2014 2017 2020" slurm_horayzon.sh

conda activate horayzon_new          # the env you used for HORAYZON before
set -e
S=data/static/$G
MOD=cosipy.utilities.aws2cosipy.createHORAYZONfields

# 1) RGI6 baseline: own bands (no -eb), 1D + 30 m (pts_list needs both)
python -m $MOD -s $S/${G}_RGI6_static_30m_new.nc -o $S/${G}_RGI6_HORAYZON-LUT_1D20m.nc \
       -e True -es 20 -d $S/${G}_RGI6_1D20m.nc
python -m $MOD -s $S/${G}_RGI6_static_30m_new.nc -o $S/${G}_RGI6_HORAYZON-LUT_30m.nc

# 2) outlines on the RGI6 bands (needs the file from step 1)
for TAG in $TAGS; do
  python -m $MOD -s $S/${G}_${TAG}_static_30m_new.nc -o $S/${G}_${TAG}_HORAYZON-LUT_1D20m.nc \
         -e True -es 20 -eb $S/${G}_RGI6_HORAYZON-LUT_1D20m.nc -d $S/${G}_${TAG}_1D20m.nc
done
