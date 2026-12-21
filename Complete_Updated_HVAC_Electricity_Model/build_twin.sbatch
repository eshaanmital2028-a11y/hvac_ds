#!/bin/bash
# Builds digital_twin_reference_FULL_resstock.parquet (ResStock insulation). Same resources as heatpump_preprocessing_steps.sbatch.
#SBATCH -A nssac_students
#SBATCH -p bii
#SBATCH -J twin_resstock
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH -o build_twin_%j.log

MODEL_DIR="/project/bii_nssac/EnergyModelling/HeatPump/Complete_Updated_HVAC_Electricity_Model"

module load miniforge
source ~/xgb-env/bin/activate
export PYTHONDONTWRITEBYTECODE=1
umask 007

cd "$MODEL_DIR" && python -u resstock_insulation.py VA && python -u build_twin_resstock.py
