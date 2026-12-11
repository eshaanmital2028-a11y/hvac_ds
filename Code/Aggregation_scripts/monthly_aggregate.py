import os, re, sys, argparse, warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

input_data_path = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/EnergyConsumption_parquet_ssp_585'
output_dir = '/project/bii_nssac/EnergyModelling/HeatPump/Output_HP/Aggregations/Monthly_ssp_585'
FIPS_LIST_PATH = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/fips_list.csv'

os.makedirs(output_dir, exist_ok = True)

METHODS = ('ROT', 'PROPER_CALC') #these are the sizing mechanisms


N_SCEN = 10 #num of trials for each sizing mechanism


FILE_RE = re.compile(r'^Output_Consumption_year(\d+)_month(\d+)_day(\d+)\.parquet$')

POOLED = {
    'COP_ROT': '_COP_ROT_mean',
    'COP_PROPER_CALC': '_COP_CAPACITY_PROPER_CALC_mean',
    'Max_Capacity_ROT': '_MAX_CAPACITY_ROT_mean',
    'Max_Capacity_PROPER_CALC': '_MAX_CAPACITY_PROPER_CALC_mean',
}


def day_columns(names):
    
    
    hourly = {
        'Tair': [c for c in names if c.startswith('Tair_hour') and '_UTC_TIME_' in c],
        'W_LOSS': [c for c in names if c.startswith('_W_loss_UTC_TIME_')],
        'Indoor_Temp': [c for c in names if c.startswith('indoor_temp_UTC_TIME_')],
    }
    
    

    for m in METHODS:
        
        hourly[f'TOTAL_INPUT_W_{m}'] = [c for c in names if c.startswith(f'AVG_TOTAL_INPUT_W_{m}_UTC_TIME_')]
        
        hourly[f'Electric_Resistance_{m}'] = [c for c in names if c.startswith(f'AVG_electric_resistance_{m}_UTC_TIME_')]
        
    unmet = {m: [f'_UNMET_COOLING_W_{m}{i}_sum' for i in range(N_SCEN)] for m in METHODS}
    
    needed = [c for cols in hourly.values() for c in cols] + list(POOLED.values()) + \
             [c for cols in unmet.values() for c in cols]
             
    missing = [c for c in needed if c not in set(names)] + [k for k, v in hourly.items() if not v]
    
    return hourly, unmet


def _clean(a):
    a = np.asarray(a, dtype='float64')
    return np.where(np.isfinite(a), a, np.nan)


def day_stats(path):
    
    names = pq.read_schema(path).names
    hourly, unmet = day_columns(names)
    
    
    cols = ['climate_key'] + [c for v in hourly.values() for c in v] + list(POOLED.values()) + \
           [c for v in unmet.values() for c in v]
    df = pd.read_parquet(path, columns=cols)
    n_hours = len(hourly['Tair'])
    out = {}
    
    
    
    with warnings.catch_warnings():
        
        warnings.simplefilter('ignore', RuntimeWarning) 
        for name, c in hourly.items():
            a = _clean(df[c].to_numpy())
            out[f'{name}__sum'] = np.nansum(a, axis=1)
            out[f'{name}__n'] = np.isfinite(a).sum(axis=1).astype('float64')
            out[f'{name}__min'] = np.nanmin(a, axis=1)
            out[f'{name}__max'] = np.nanmax(a, axis=1)
            out[f'{name}__nz'] = (np.nan_to_num(a) > 0).sum(axis=1).astype('float64')
        for name, c in POOLED.items():  
            a = _clean(df[c].to_numpy())
            out[f'{name}__wsum'] = np.nan_to_num(a) * n_hours
            out[f'{name}__wn'] = np.where(np.isfinite(a), n_hours, 0).astype('float64')
            
        for m, c in unmet.items():  
            u = _clean(df[c].to_numpy())
            
            
            
            out[f'Unmet_Cooling_W_{m}__sum'] = np.nan_to_num(np.nanmean(u, axis=1))
            
    return df['climate_key'].to_numpy(), out, n_hours


def accumulate(acc, keys, day, n_hours):
    if acc is None:
        return {'keys': keys, 'hours': n_hours, 'days': 1, 'v': {k: v.copy() for k, v in day.items()}}
    if not np.array_equal(keys, acc['keys']):
        pos = pd.Index(acc['keys']).get_indexer(keys)
        day = {k: _reorder(v, pos) for k, v in day.items()}
    for k, v in day.items():
        if k.endswith('__min'):
            acc['v'][k] = np.fmin(acc['v'][k], v)
        elif k.endswith('__max'):
            acc['v'][k] = np.fmax(acc['v'][k], v)
        else:
            acc['v'][k] = acc['v'][k] + v
    acc['hours'] += n_hours
    acc['days'] += 1
    return acc


def _reorder(v, pos):
    out = np.empty_like(v)
    out[pos] = v
    return out


def _div(a, b):
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def finalize(acc, fips, year, month):
    v = acc['v']
    r = pd.DataFrame({'climate_key': acc['keys']})
    r['fips'] = fips; r['year'] = year; r['month'] = month
    r['n_hours'] = acc['hours']; r['n_days'] = acc['days']

    r['Tair_mean'] = _div(v['Tair__sum'], v['Tair__n'])
    r['Tair_min'] = v['Tair__min']; r['Tair_max'] = v['Tair__max']
    r['W_LOSS_mean'] = _div(v['W_LOSS__sum'], v['W_LOSS__n']); r['W_LOSS_max'] = v['W_LOSS__max']
    r['Indoor_Temp_Mean'] = _div(v['Indoor_Temp__sum'], v['Indoor_Temp__n'])
    r['Indoor_Temp_Min'] = v['Indoor_Temp__min']
    for m in METHODS:
        t, e = f'TOTAL_INPUT_W_{m}', f'Electric_Resistance_{m}'
        r[f'{t}_Sum'] = v[f'{t}__sum']
        r[f'{t}_Mean'] = _div(v[f'{t}__sum'], v[f'{t}__n'])
        r[f'{t}_Max'] = v[f'{t}__max']
        r[f'{e}_Sum'] = v[f'{e}__sum']
        r[f'{e}_Mean'] = _div(v[f'{e}__sum'], v[f'{e}__n'])
        r[f'{e}_Max'] = v[f'{e}__max']
        r[f'{e}_NonZeroHours'] = v[f'{e}__nz'].astype('int32')
        r[f'Unmet_Cooling_W_{m}_Sum'] = v[f'Unmet_Cooling_W_{m}__sum']
        r[f'Unmet_Cooling_W_{m}_Mean'] = v[f'Unmet_Cooling_W_{m}__sum'] / acc['hours']
        r[f'COP_{m}_Mean'] = _div(v[f'COP_{m}__wsum'], v[f'COP_{m}__wn'])
        r[f'Max_Capacity_{m}_Mean'] = _div(v[f'Max_Capacity_{m}__wsum'], v[f'Max_Capacity_{m}__wn'])
    return r


def process_county(fips, in_root=input_data_path, out_root=output_dir):
    county_path = os.path.join(in_root, f'county_{fips}')
    months = {}
    for f in os.listdir(county_path):
        m = FILE_RE.match(f)
        if m:
            y, mo, d = map(int, m.groups())
            months.setdefault((y, mo), []).append((d, f))
    out_folder = os.path.join(out_root, f'county_{fips}')
    os.makedirs(out_folder, exist_ok=True)
    for (year, month), files in sorted(months.items()):
        acc = None
        for _, f in sorted(files):
            keys, stats, n_hours = day_stats(os.path.join(county_path, f))
            acc = accumulate(acc, keys, stats, n_hours)
        res = finalize(acc, fips, year, month)
        res.to_parquet(os.path.join(out_folder, f'Monthly_year{year}_month{month:02d}.parquet'), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('idx', nargs='?', type=int)
    
    p.add_argument('--fips', type=int)
    
    p.add_argument('--input-root', default=input_data_path)
    
    p.add_argument('--output-dir', default=output_dir)
    
    a = p.parse_args()
    
    fips = a.fips if a.fips is not None else int(pd.read_csv(FIPS_LIST_PATH)['fips'].tolist()[a.idx])
    process_county(fips, a.input_root, a.output_dir)


if __name__ == '__main__':
    main()