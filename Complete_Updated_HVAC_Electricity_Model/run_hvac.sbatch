#!/bin/bash
# sbatch run_hvac.sbatch <baseline|245|585> <county fips> <all|ehp>
# optional after those: --pumps 1-10  --sizing percentile|rot|both  --start 2020-07-01 --end 2020-07-31  --out DIR
#                       --twin original|resstock
#SBATCH -A nssac_students
#SBATCH -p bii
#SBATCH -J hvac
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH -o hvac_%j.log

MODEL_DIR="/project/bii_nssac/EnergyModelling/HeatPump/Complete_Updated_HVAC_Electricity_Model"

module load miniforge
source ~/xgb-env/bin/activate
export PYTHONDONTWRITEBYTECODE=1
umask 007

python -u "$MODEL_DIR/hvac_model.py" "$@"
