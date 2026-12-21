#!/bin/bash
# Applies the Virginia random forest (heat_pump_homes_va.parquet), then runs the checks.
#SBATCH -A nssac_students
#SBATCH -p bii
#SBATCH -J hvac_adoption
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o adoption_%j.log

MODEL_DIR="/project/bii_nssac/EnergyModelling/HeatPump/Complete_Updated_HVAC_Electricity_Model"

module load miniforge
source ~/xgb-env/bin/activate
export PYTHONDONTWRITEBYTECODE=1
umask 007

rm -f "$MODEL_DIR/heat_pump_homes.parquet"      # an earlier file with mixed-up random draws
WORK=$(mktemp -d /scratch/$USER/hvac_check_XXXXXX)
cd "$MODEL_DIR" && python -u -W ignore adoption.py && python -u -W ignore check.py "$WORK"
STATUS=$?
rm -rf "$WORK"
exit $STATUS
