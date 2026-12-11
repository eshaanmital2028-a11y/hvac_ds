"""
Uncertainty across the 10 heat pump options ("seeds") in the energy model.

STAGE 1  (per county; run as a SLURM array, one county per task)
  Reads every county_<fips>/Output_Consumption_year<Y>_month<M>_day<D>.parquet and keeps
  only small summaries in OUTPUT_DIR/county_<fips>/:
    summary_daily.csv    one row per day x scenario x method: summed variances, totals, HP count
    summary_hh.parquet   per household: equipment per scenario + each pump's total over all days
  Nothing per-household-per-day is written unless you ask for it (--save-daily), which
  is what filled the disk quota before.

STAGE 2  (once, after all counties finish)
  Combines the county summaries and, for heat pump households (HVAC_Equipment_Scenario_k == 1),
  for each scenario and sizing method, prints the total over the whole simulated period with:
    best estimate  each household keeps the same pump for the whole period; std across the
                   10 pumps per household, households combined in quadrature (independent)
    lower bound    every household-hour independent: sqrt(sum of all hourly variances)
    upper bound    all households err in the same direction: plain sum of household stds
  Writes yearly_uncertainty.csv, daily_uncertainty.csv, daily_uncertainty_scenario<k>.png/.pdf.

The simulated period is taken as ALL files found (e.g. 2019-12-31 19:00 EST to 2020-12-31
18:00 EST for a UTC calendar year), not split by the year in the file name. Partial days at
the ends count toward the total but are left off the daily plot.

Hourly values are mean power in W over one-hour steps, so totals are in Wh.

Usage
  python seed_std_daily.py IN/county_51001 [OUTPUT_DIR] --workers 8 --skip-summary   # stage 1
  python seed_std_daily.py - [OUTPUT_DIR] --skip-stage1                               # stage 2
  python seed_std_daily.py IN [OUTPUT_DIR] --workers 8                                # both
"""

import argparse
import glob
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEFAULT_OUT = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Uncertainty'

N_PUMPS = 10
METHODS = ('ROT', 'PROPER_CALC')
METRICS = ('TOTAL_INPUT_W', 'HEATING', 'COOLING', 'electric_resistance', 'UNMET_COOLING_W')
SCENARIO_COLS = ['HVAC_Equipment_Scenario_1', 'HVAC_Equipment_Scenario_2', 'HVAC_Equipment_Scenario_3']
HVAC_HP = 1
FULL_DAY_HOURS = 23  # days with fewer hours are partial (ends of the period)

UTC_TAG = '_UTC_TIME_'
SUFFIX_ANCHOR = '_W_loss' + UTC_TAG
DATE_RE = re.compile(r'year(\d+)_month(\d+)_day(\d+)\.parquet$')


# --------------------------------------------------------------------------- per-file maths

def hour_suffixes(columns):
    sufs = [c[len(SUFFIX_ANCHOR):] for c in columns if c.startswith(SUFFIX_ANCHOR)]
    return sorted(sufs, key=lambda s: pd.Timestamp(s.split('_NY_TIME_')[0]))


def compute(df, suffixes, metrics, ddof=1, hourly=False):
    """Per-household stats for each metric x method. Returns dict of column -> array."""
    out = {}
    n_hours = len(suffixes)
    for method in METHODS:
        for metric in metrics:
            cols = [f'_{metric}_{method}{i}{UTC_TAG}{s}' for i in range(N_PUMPS) for s in suffixes]
            if any(c not in df.columns for c in cols):
                continue
            arr = df[cols].to_numpy(dtype='float64').reshape(len(df), N_PUMPS, n_hours)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                hourly_std = np.nanstd(arr, axis=1, ddof=ddof)
                all_nan = np.isnan(hourly_std).all(axis=1)
                rss = np.sqrt(np.nansum(hourly_std ** 2, axis=1))
                rss[all_nan] = np.nan
                per_pump = arr.sum(axis=2)  # NaN if any hour missing for that pump
                direct = np.nanstd(per_pump, axis=1, ddof=ddof)
                mean = np.nanmean(per_pump, axis=1)
            if hourly:
                for h, suf in enumerate(suffixes):
                    out[f'STD_{metric}_{method}{UTC_TAG}{suf}'] = hourly_std[:, h]
            for i in range(N_PUMPS):
                out[f'DAILY_TOTAL_{metric}_{method}{i}'] = per_pump[:, i]
            out[f'DAILY_STD_RSS_{metric}_{method}'] = rss
            out[f'DAILY_STD_DIRECT_{metric}_{method}'] = direct
            out[f'DAILY_MEAN_TOTAL_{metric}_{method}'] = mean
            out[f'N_VALID_PUMPS_{metric}_{method}'] = np.isfinite(per_pump).sum(axis=1)
    return out


def needed_columns(schema_names, metrics):
    pattern = re.compile(r'^_(' + '|'.join(metrics) + r')_(' + '|'.join(METHODS) + r')\d' + UTC_TAG)
    keep = {'climate_key', *SCENARIO_COLS}
    return [c for c in schema_names if c in keep or c.startswith(SUFFIX_ANCHOR) or pattern.match(c)]


def hp_masks(equip):
    """equip: DataFrame of scenario columns (may be empty) -> {scenario: bool mask}."""
    if equip.shape[1] == 0:
        return {0: np.ones(len(equip), dtype=bool)}
    return {int(c[-1]): (pd.to_numeric(equip[c], errors='coerce') == HVAC_HP).to_numpy()
            for c in equip.columns}


def day_file(path, metric, ddof, save_dir, save_hourly):
    """Process one daily file. Returns small pieces for the county accumulator."""
    m = DATE_RE.search(path)
    date = pd.Timestamp(*map(int, m.groups())) if m else pd.NaT
    names = pq.read_schema(path).names
    metrics = METRICS if save_dir else (metric,)  # read only what is needed
    df = pd.read_parquet(path, columns=needed_columns(names, metrics), engine='pyarrow')
    suffixes = hour_suffixes(df.columns)
    if not suffixes:
        return dict(path=path, error='no hourly columns found')

    stats = compute(df, suffixes, metrics, ddof=ddof, hourly=save_hourly)
    equip = df[[c for c in SCENARIO_COLS if c in df.columns]]
    masks = hp_masks(equip)

    rows, totals = [], {}
    for meth in METHODS:
        key = f'DAILY_STD_DIRECT_{metric}_{meth}'
        if key not in stats:
            continue
        direct = stats[key]
        rss = stats[f'DAILY_STD_RSS_{metric}_{meth}']
        mean = stats[f'DAILY_MEAN_TOTAL_{metric}_{meth}']
        totals[meth] = np.column_stack([stats[f'DAILY_TOTAL_{metric}_{meth}{i}'] for i in range(N_PUMPS)])
        for s, mask in masks.items():
            rows.append(dict(date=date, n_hours=len(suffixes), scenario=s, method=meth,
                             var_best=np.nansum(direct[mask] ** 2),
                             var_lower=np.nansum(rss[mask] ** 2),
                             sum_std=np.nansum(direct[mask]),
                             total=np.nansum(mean[mask]),
                             n_hp=int(mask.sum())))

    if save_dir:
        out = pd.DataFrame({k: v.astype('float32') if v.dtype.kind == 'f' else v for k, v in stats.items()})
        out.insert(0, 'climate_key', df['climate_key'].to_numpy())
        for c in equip.columns:
            out[c] = equip[c].to_numpy()
        os.makedirs(save_dir, exist_ok=True)
        out.to_parquet(os.path.join(save_dir, os.path.basename(path).replace('Output_Consumption', 'Seed_STD')),
                       index=False, compression='zstd')

    return dict(path=path, keys=df['climate_key'].to_numpy(), equip=equip.reset_index(drop=True),
                rows=rows, totals=totals, n_hh=len(df), n_hours=len(suffixes))


# --------------------------------------------------------------------------- stage 1

def stage1_county(files, county_out, ex, args):
    save_dir = os.path.join(county_out, 'daily') if args.save_daily else None
    keys, equip, acc, rows = None, None, {}, []
    n = len(files)
    it = (ex.map(day_file, files, [args.metric] * n, [args.ddof] * n, [save_dir] * n, [args.save_hourly] * n)
          if ex else (day_file(f, args.metric, args.ddof, save_dir, args.save_hourly) for f in files))

    for r in it:
        if 'error' in r:
            print(f"{r['path']}: {r['error']}", flush=True)
            continue
        if keys is None:
            keys, equip = r['keys'], r['equip']
            pos = None
        else:
            pos = pd.Index(r['keys']).get_indexer(keys)
            if (pos < 0).any():
                raise ValueError(f"{r['path']}: household set differs from other days")
        for meth, arr in r['totals'].items():
            arr = arr if pos is None else arr[pos]
            if meth not in acc:
                acc[meth] = np.zeros_like(arr)
            acc[meth] += arr  # NaN propagates: a pump missing on any day drops out of that household's std
        rows += r['rows']
        print(f"{os.path.basename(r['path'])}: {r['n_hh']} households, {r['n_hours']} hours", flush=True)

    if keys is None:
        print(f'{county_out}: nothing processed', flush=True)
        return
    os.makedirs(county_out, exist_ok=True)
    pd.DataFrame(rows).sort_values(['date', 'scenario', 'method']).to_csv(
        os.path.join(county_out, 'summary_daily.csv'), index=False)
    hh = pd.DataFrame({'climate_key': keys})
    for c in equip.columns:
        hh[c] = equip[c].to_numpy()
    for meth, arr in acc.items():
        for i in range(N_PUMPS):
            hh[f'PERIOD_TOTAL_{args.metric}_{meth}{i}'] = arr[:, i]
    hh.to_parquet(os.path.join(county_out, 'summary_hh.parquet'), index=False)
    print(f'Wrote summaries to {county_out}', flush=True)


def find_inputs(path):
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _, names in os.walk(path):
        files += [os.path.join(root, n) for n in names
                  if n.startswith('Output_Consumption') and n.endswith('.parquet')]
    return sorted(files)


def stage1(args):
    files = find_inputs(args.input)
    if not files:
        sys.exit(f'No Output_Consumption*.parquet files found under {args.input}')
    by_county = {}
    for f in files:
        by_county.setdefault(os.path.basename(os.path.dirname(os.path.abspath(f))), []).append(f)
    print(f'Stage 1: {len(files)} file(s) in {len(by_county)} county folder(s), '
          f'{args.workers} worker(s), metric={args.metric}, ddof={args.ddof}', flush=True)
    ex = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    try:
        for county, cfiles in sorted(by_county.items()):
            stage1_county(cfiles, os.path.join(args.output_dir, county), ex, args)
    finally:
        if ex:
            ex.shutdown()


# --------------------------------------------------------------------------- stage 2

def pick_unit(value_wh):
    for factor, unit in ((1e12, 'TWh'), (1e9, 'GWh'), (1e6, 'MWh'), (1e3, 'kWh')):
        if abs(value_wh) >= factor:
            return factor, unit
    return 1.0, 'Wh'


def set_font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    name = 'DejaVu Sans'
    for cand in ('Helvetica', 'Helvetica Neue', 'Nimbus Sans', 'Nimbus Sans L',
                 'TeX Gyre Heros', 'Arial', 'Liberation Sans'):
        if cand in available:
            name = cand
            break
    if name not in ('Helvetica', 'Helvetica Neue'):
        print(f'Helvetica not installed here; using {name}. Copy Helvetica .ttf files into '
              '~/.fonts and delete ~/.cache/matplotlib to use it.', flush=True)
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [name],
        'font.size': 20, 'axes.titlesize': 24, 'axes.labelsize': 22,
        'xtick.labelsize': 18, 'ytick.labelsize': 18, 'legend.fontsize': 18,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


PLOT_TITLE = ('Daily Aggregate Load Uncertainty across 10 seeds for EHP unit selection\n'
              '(Comparison of Scenario {a} vs. Scenario {b})')
SCENARIO_COLORS = ('#1f5fa5', '#d1562e', '#2e8b57')
METHOD_LABELS = {'ROT': 'Rule-of-thumb sizing', 'PROPER_CALC': 'Load-calculation sizing'}


def daily_energy_table(daily, scenarios):
    """Average daily aggregate energy use and uncertainty over full days, per scenario x method."""
    d = daily[daily['scenario'].isin(scenarios) & (daily['n_hours'] >= FULL_DAY_HOURS)].copy()
    d['std_best'] = np.sqrt(d['var_best'])
    t = d.groupby(['scenario', 'method'], as_index=False).agg(
        n_full_days=('date', 'nunique'), n_hp=('n_hp', 'max'),
        avg_daily_use_Wh=('total', 'mean'), avg_daily_std_Wh=('std_best', 'mean'))
    t['avg_daily_use_per_hp_kWh'] = t['avg_daily_use_Wh'] / t['n_hp'] / 1e3
    t['avg_rel_std_pct'] = 100 * t['avg_daily_std_Wh'] / t['avg_daily_use_Wh']
    return t


def print_daily_energy(t):
    print('AVERAGE DAILY ENERGY USE, HEAT PUMP HOUSEHOLDS (full days only, mean over 10 pumps)')
    print('-' * 80)
    for _, r in t.iterrows():
        f, u = pick_unit(r['avg_daily_use_Wh'])
        fs, us = pick_unit(r['avg_daily_std_Wh'])
        print(f'scenario {int(r["scenario"])}  {r["method"]:<12} {r["avg_daily_use_Wh"] / f:,.2f} {u}/day '
              f'({r["avg_daily_use_per_hp_kWh"]:.1f} kWh per HP household/day), '
              f'avg daily 1σ {r["avg_daily_std_Wh"] / fs:,.3f} {us} ({r["avg_rel_std_pct"]:.2f}%)')
    print('-' * 80 + '\n', flush=True)


def plot_comparison(daily, out_dir, scenarios=(1, 2)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    try:
        import seaborn as sns
        sns.set_theme(style='whitegrid', context='talk')
    except ImportError:
        pass
    set_font()

    d = daily[daily['scenario'].isin(scenarios) & (daily['n_hours'] >= FULL_DAY_HOURS)].copy()
    if d.empty:
        print(f'No full days for scenarios {scenarios}; skipping plot', flush=True)
        return
    d['best'] = np.sqrt(d['var_best'])
    factor, unit = pick_unit(d['best'].max())
    energy = daily_energy_table(daily, scenarios).set_index(['scenario', 'method'])

    methods = [m for m in METHODS if m in set(d['method'])]
    fig, axes = plt.subplots(len(methods), 1, figsize=(16, 6.5 * len(methods)), sharex=True, squeeze=False)
    for ax, meth in zip(axes[:, 0], methods):
        for s, color in zip(scenarios, SCENARIO_COLORS):
            g = d[(d['method'] == meth) & (d['scenario'] == s)].sort_values('date')
            if g.empty:
                continue
            avg = energy.loc[(s, meth), 'avg_daily_use_Wh']
            fa, ua = pick_unit(avg)
            ax.plot(g['date'], g['best'] / factor, lw=2.5, color=color,
                    label=f'Scenario {s} (avg. daily energy use {avg / fa:,.1f} {ua})')
        ax.set_title(METHOD_LABELS.get(meth, meth))
        ax.set_ylabel(f'1σ uncertainty ({unit})')
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper center', frameon=False, ncol=1)
    axes[-1, 0].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axes[-1, 0].set_xlabel('Day of year')
    fig.suptitle(PLOT_TITLE.format(a=scenarios[0], b=scenarios[1]), y=1.0)
    fig.tight_layout()
    tag = '_vs_'.join(str(s) for s in scenarios)
    for ext in ('png', 'pdf'):
        path = os.path.join(out_dir, f'daily_uncertainty_scenario{tag}.{ext}')
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f'Saved {path}', flush=True)
    plt.close(fig)


def plot_only(args):
    path = os.path.join(args.output_dir, 'daily_uncertainty.csv')
    if not os.path.exists(path):
        sys.exit(f'{path} not found; run the summary (stage 2) first')
    daily = pd.read_csv(path, parse_dates=['date'])
    t = daily_energy_table(daily, args.compare)
    print_daily_energy(t)
    t.to_csv(os.path.join(args.output_dir, 'daily_energy_use.csv'), index=False)
    plot_comparison(daily, args.output_dir, tuple(args.compare))


def stage2(args):
    counties = sorted(d for d in glob.glob(os.path.join(args.output_dir, 'county_*'))
                      if os.path.exists(os.path.join(d, 'summary_hh.parquet')))
    if not counties:
        sys.exit(f'No county summaries in {args.output_dir}; run stage 1 first')
    print(f'Stage 2: combining {len(counties)} counties', flush=True)

    daily_parts, yearly_rows = [], []
    for cdir in counties:
        daily_parts.append(pd.read_csv(os.path.join(cdir, 'summary_daily.csv'), parse_dates=['date']))
        hh = pd.read_parquet(os.path.join(cdir, 'summary_hh.parquet'))
        masks = hp_masks(hh[[c for c in SCENARIO_COLS if c in hh.columns]])
        for meth in METHODS:
            cols = [f'PERIOD_TOTAL_{args.metric}_{meth}{i}' for i in range(N_PUMPS)]
            if not all(c in hh.columns for c in cols):
                sys.exit(f'{cdir}: no {args.metric} totals; rerun stage 1 with --metric {args.metric}')
            arr = hh[cols].to_numpy('float64')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                hh_std = np.nanstd(arr, axis=1, ddof=args.ddof)
                hh_mean = np.nanmean(arr, axis=1)
            for s, mask in masks.items():
                yearly_rows.append(dict(scenario=s, method=meth,
                                        var_best=np.nansum(hh_std[mask] ** 2),
                                        sum_std=np.nansum(hh_std[mask]),
                                        total=np.nansum(hh_mean[mask]),
                                        n_hp=int(mask.sum()),
                                        n_hp_no_valid_std=int((mask & ~np.isfinite(hh_std)).sum()),
                                        n_counties=1))

    keys = ['scenario', 'method']
    daily = (pd.concat(daily_parts)
             .groupby(['date'] + keys, as_index=False)
             .agg(n_hours=('n_hours', 'max'), var_best=('var_best', 'sum'), var_lower=('var_lower', 'sum'),
                  sum_std=('sum_std', 'sum'), total=('total', 'sum'), n_hp=('n_hp', 'sum')))
    period = daily.groupby(keys, as_index=False).agg(
        var_lower=('var_lower', 'sum'), n_days=('date', 'nunique'), n_hours=('n_hours', 'sum'),
        start=('date', 'min'), end=('date', 'max'))
    yearly = pd.DataFrame(yearly_rows).groupby(keys, as_index=False).sum(numeric_only=True).merge(period, on=keys)

    yearly['total_Wh'] = yearly['total']
    yearly['std_best_Wh'] = np.sqrt(yearly['var_best'])
    yearly['std_lower_Wh'] = np.sqrt(yearly['var_lower'])
    yearly['std_upper_Wh'] = yearly['sum_std']
    yearly['rel_best_pct'] = 100 * yearly['std_best_Wh'] / yearly['total_Wh']
    out_y = yearly[keys + ['start', 'end', 'n_days', 'n_hours', 'n_counties', 'n_hp', 'n_hp_no_valid_std',
                           'total_Wh', 'std_best_Wh', 'std_lower_Wh', 'std_upper_Wh', 'rel_best_pct']]
    out_y.to_csv(os.path.join(args.output_dir, 'yearly_uncertainty.csv'), index=False)
    daily.assign(std_best_Wh=np.sqrt(daily['var_best']), std_lower_Wh=np.sqrt(daily['var_lower'])) \
         .to_csv(os.path.join(args.output_dir, 'daily_uncertainty.csv'), index=False)

    r0 = out_y.iloc[0]
    print('\n' + '=' * 80)
    print(f'TOTAL {args.metric} UNCERTAINTY, ALL HEAT PUMP HOUSEHOLDS (1 sigma across 10 pumps)')
    print(f'Period: {r0["start"]:%Y-%m-%d} to {r0["end"]:%Y-%m-%d} (EST dates), '
          f'{int(r0["n_hours"])} hours, {int(r0["n_counties"])} counties')
    print('=' * 80)
    for _, r in out_y.iterrows():
        f, u = pick_unit(r['total_Wh'])
        who = 'all households' if r['scenario'] == 0 else f'scenario {int(r["scenario"])}'
        print(f'{who:<15} {r["method"]:<12} {int(r["n_hp"]):>10,} HP households')
        print(f'    total  {r["total_Wh"] / f:,.3f} {u}  ±  {r["std_best_Wh"] / f:,.4f} {u}  '
              f'({r["rel_best_pct"]:.3f}%)   <- best estimate')
        print(f'    upper bound (all households err together): {r["std_upper_Wh"] / f:,.4f} {u}')
        if r['n_hp_no_valid_std']:
            print(f'    note: {int(r["n_hp_no_valid_std"]):,} HP households had <2 pumps with complete data')
    if out_y['n_hours'].nunique() > 1 or r0['n_hours'] not in (8760, 8784):
        print(f'    warning: period is {int(r0["n_hours"])} hours, not a full year')
    print('=' * 80 + '\n', flush=True)

    t = daily_energy_table(daily, args.compare)
    print_daily_energy(t)
    t.to_csv(os.path.join(args.output_dir, 'daily_energy_use.csv'), index=False)
    plot_comparison(daily, args.output_dir, tuple(args.compare))


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input', help='Output_Consumption folder or county folder (ignored with --skip-stage1)')
    p.add_argument('output_dir', nargs='?', default=DEFAULT_OUT)
    p.add_argument('--ddof', type=int, default=1, help='1 = sample std (default); 0 = population std')
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    p.add_argument('--metric', default='TOTAL_INPUT_W', choices=METRICS)
    p.add_argument('--compare', type=int, nargs=2, default=[1, 2], metavar=('A', 'B'),
                   help='two scenarios to compare in the plot (default 1 2)')
    p.add_argument('--plot-only', action='store_true',
                   help='just redraw the plot from OUTPUT_DIR/daily_uncertainty.csv')
    p.add_argument('--save-daily', action='store_true',
                   help='also keep per-household daily stats (float32, zstd); needs a lot of disk')
    p.add_argument('--save-hourly', action='store_true', help='with --save-daily, add hourly stds too')
    p.add_argument('--skip-stage1', action='store_true')
    p.add_argument('--skip-summary', action='store_true')
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.plot_only:
        plot_only(args)
        return
    if not args.skip_stage1:
        stage1(args)
    if not args.skip_summary:
        stage2(args)


if __name__ == '__main__':
    main()