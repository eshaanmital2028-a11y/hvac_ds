#!/bin/bash
#SBATCH -A nssac_students
#SBATCH -p bii
#SBATCH -J hvac_check
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -o check_%j.log

MODEL_DIR="/project/bii_nssac/EnergyModelling/HeatPump/Complete_Updated_HVAC_Electricity_Model"

module load miniforge
source ~/xgb-env/bin/activate
export PYTHONDONTWRITEBYTECODE=1

WORK=$(mktemp -d /scratch/$USER/hvac_check_XXXXXX)
cd "$MODEL_DIR" && python -u -W ignore check.py "$WORK"
STATUS=$?
rm -rf "$WORK"
exit $STATUS
