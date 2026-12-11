import os
import re
import sys
import csv
import glob
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption'
FIPS_LIST_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/fips_list.csv'

PATTERN = re.compile(r'^_TOTAL_INPUT_W_PROPER_CALC\d+_(UTC_TIME_.+)$')  
AVG_PREFIX = '_TOTAL_INPUT_W_PROPER_CALC_AVG_'


def header(path):
    with open(path, newline='') as f:
        return next(csv.reader(f), [])


def process(path):
    try:
        cols = header(path)

        if any(c.startswith(AVG_PREFIX) for c in cols):
            return path, 'skipped'

        groups = {}
        for c in cols:
            m = PATTERN.match(c)
            if m:
                groups.setdefault(m.group(1), []).append(c)
        if not groups:
            return path, 'no PROPER_CALC columns'

        table = pacsv.read_csv(path)
        for suffix, group_cols in groups.items():
            arr = np.column_stack([
                table.column(c).to_numpy(zero_copy_only=False).astype('float64')
                for c in group_cols
            ])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  #
                mean = np.nanmean(arr, axis=1)                    #
            table = table.append_column(AVG_PREFIX + suffix, pa.array(mean))

        tmp = f'{path}.{os.getpid()}.tmp'
        pacsv.write_csv(table, tmp)
        os.replace(tmp, path)
        return path, 'updated'

    except Exception as e:
        return path, f'ERROR {e!r}'


def main(idx):
    fips_list = pd.read_csv(FIPS_LIST_PATH)['fips'].tolist()
    if idx >= len(fips_list):
        print(f"Index {idx} is beyond the {len(fips_list)} counties, nothing to do", flush=True)
        return
    fips = int(fips_list[idx])

    files = sorted(glob.glob(os.path.join(OUTPUT_DIR, f'county_{fips}', 'Output_Consumption_*.csv')))
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    print(f"County {fips}: {len(files)} daily files, {workers} workers", flush=True)

    status = Counter()
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (path, result) in enumerate(ex.map(process, files), 1):
            status[result if not result.startswith('ERROR') else 'error'] += 1
            if result not in ('updated', 'skipped'):
                print(f"  {os.path.basename(path)}: {result}", flush=True)
                if result.startswith('ERROR'):
                    errors.append(path)
            if i % 30 == 0:
                print(f"  {i}/{len(files)} files processed", flush=True)

    print(f"County {fips} done: {dict(status)}", flush=True)
    if errors:
        sys.exit(1)  

if __name__ == '__main__':
    main(int(sys.argv[1]))