"""This file will give the 24-hour occupancy of all synthetic households and will be outputted in OUTPUT_FOLDER."""

import os
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

INPUT_OCCUPANCY_FOLDER = '/project/bii_nssac/EnergyModelling/nssac/stateLevel'
OCCUPANCY_STR = 'houseOccupancy_'
INPUT_ATUS_FOLDER = '/project/bii_nssac/EnergyModelling/nssac/stateLevel'
ATUS_STR = 'ATUS_2019_'
OUTPUT_FOLDER = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/OCCUPANCY'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the Preprocessing folder


atus_files = [filename for filename in os.listdir(INPUT_ATUS_FOLDER) if filename__contains__(ATUS_STR)]
occupancy_files = [filename for filename in os.listdir(INPUT_OCCUPANCY_FOLDER) if filename__contains__(OCCUPANCY_STR)]

assert len(atus_files) == len(occupancy_files), (f"File count mismatch: {len(occupancy_files)} occupancy files vs. {len(atus_files) ATUS files.}")

def process_file(file)
    state = file[10:12]
    output = f'houseOccupancy_{state}_aggregated.csv'

    house_occ = pd.read_csv(os.path.join(INPUT_OCCUPANCY_FOLDER, OCCUPANCY_STR + state + '.csv' ))
    atus = pd.read_csv(os.path.join(INPUT_ATUS_FOLDER, file ))
    atus_hid_pid = atus[['HID', 'PID']].drop_duplicates()
    house_occ = house_occ.merge(atus_hid_pid, on='PID', how='inner')
    list_of_times = []
    for i in range(24):
        list_of_times.append('t' + str(i))
    house_ids = house_occ.groupby('HID')[list_of_times].agg('sum').reset_index()
    house_ids.to_csv(os.path.join(OUTPUT_FOLDER, output), index=False)
    print("Processed state: " + state)

if __name__ == "__main__":
    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with ProcessPoolExecutor(max_workers = num_workers) as executer:
        results = list(executier.map(process_file, atus_files))

    print(f'Finished processing {len(results)} states')
