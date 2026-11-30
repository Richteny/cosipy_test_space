#!/bin/bash -l

#SBATCH --job-name="Batch0"
#SBATCH --qos=short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=20
##SBATCH --ntasks=40
#SBATCH --chdir=/data/scratch/richteny/thesis/cosipy_test_space/
#SBATCH --account=morsanat
#SBATCH --error=Control_master.err
##SBATCH --reservation=PyMC
#SBATCH --partition=compute
#SBATCH --output=Control_master.out
#SBATCH --exclude=node01,node02
##SBATCH --nodelist=node18
##SBATCH --mail-type=ALL

##ntasks between 10 and 20 
##chdir and python below must have current cosipy folder

echo $SLURM_CPUS_ON_NODE

#conda activate cspy
#conda activate pymc3_env
conda activate pymc_env
#module load anaconda/2019.07
#export DASK_DISTRIBUTED__LOGGING__DISTRIBUTED="WARNING"

python -u run_cosipy_from_list.py 0 DKM_exp-Q_list.csv

#python -u /data/scratch/richteny/thesis/cosipy_test_space/COSIPY.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/FAST_spotpy.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/pymc_calibration.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/synthetic_pymc_calibration.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/spotpy_run_fromlist.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/spotpy_finalmcmc_ensemble.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/LHS_surrogate_parameters.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/EMERGENCY_pymc_calibration.py

#python -u /data/scratch/richteny/thesis/cosipy_test_space/point_COSIPY.py
#python -u /data/scratch/richteny/thesis/cosipy_test_space/point_LHS_surrogate_parameters.py

#python -u /data/scratch/richteny/thesis/cosipy_test_space/run_percolation_test.py

#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_run_fromlist.py "/data/scratch/richteny/for_emulator/Halji/LHS-narrow/LHS_Posterior_batch_0.csv"
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_run_fromlist.py "/data/scratch/richteny/for_emulator/Abramov/LHS-narrow/Abramov_LHS_Posterior_batch_0.csv"
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_run_fromlist.py "/data/scratch/richteny/for_emulator/Abramov/LHS-narrow/Abramov_lhs_redo_and_new_part_1.csv"

#RERUN THESE
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-wide_fromlist.py 0
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-wide_fromlist.py 1
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-wide_fromlist.py 2
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-wide_fromlist.py 3

#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-narrow-A_fromlist.py 0
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-narrow-A_fromlist.py 1
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-narrow-A_fromlist.py 2
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-narrow-A_fromlist.py 3
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs-narrow-A_fromlist.py 4

#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 0
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 1
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 2
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 3
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 4
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 5
#python -u /data/scratch/richteny/thesis/cosipy_test_space/cosipy_lhs_round2.py 6

#python -u /data/scratch/richteny/thesis/cosipy_test_space/run_gsa.py 0
#python -u /data/scratch/richteny/thesis/cosipy_test_space/run_gsa_forcing.py 0
#python -u /data/scratch/richteny/thesis/cosipy_test_space/run_gsa_forcing.py 3 
#python -u /data/scratch/richteny/thesis/cosipy_test_space/sobol_COSIPY.py
