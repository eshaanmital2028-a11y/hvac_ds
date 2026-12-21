#!/bin/bash
#SBATCH -A nssac_students
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH -p bii
#SBATCH -o /scratch/hub3nm/heatpump_preprocessing_steps
#SBATCH -e /scratch/hub3nm/heatpump_preprocessing_steps.err
#SBATCH --mem=64G

module load miniforge
source ~/xgb-env/bin/activate

cd /project/bii_nssac/EnergyModelling/HeatPump/Code/Energy_Modeling
python3 heatpump_preprocessing_steps.py
