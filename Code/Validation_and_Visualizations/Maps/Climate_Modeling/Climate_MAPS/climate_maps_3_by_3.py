import os
import textwrap

import geopandas as gpd
import mapclassify
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch

CITIES_SHAPEFILE = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/VA_Cities_7825959152437092207.zip'
HOUSEHOLDS_CSV = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/virginia_synthetic_households_full_results.csv'
TRACTS_SHAPEFILE = '/project/bii_nssac/EnergyModelling/HeatPump/EnergyModeling_InputFiles/tl_2026_51_tract'

# Household-level files written by climate_aggregations.py
ENERGY_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/Climate_Modeling'
OUTPUT_DIR = '/project/bii_nssac/EnergyModelling/HeatPump/Code/Validation_and_Visualizations/Maps/Climate_Modeling'

# Column order in every figure

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']


ENERGY_FILES = {
    'Baseline': os.path.join(ENERGY_DIR, 'EnergyConsumption_parquet_FULL.parquet'),
    'SSP2-4.5 (2041-2060)': os.path.join(ENERGY_DIR, 'EnergyConsumption_parquet_FULL_SSP245.parquet'),
    'SSP5-8.5 (2041-2060)': os.path.join(ENERGY_DIR, 'EnergyConsumption_parquet_FULL_SSP585.parquet'),
}

# Change these labels to the equipment each scenario represents

SCENARIO_LABELS = {1: 'Current (2020)', 2: 'All Electric Resistance households get EHP', 3: 'All Electric Resistance households and 50% of Non-NG/Non-Electric Heat Households get EHP'}

RELEVANT_CITIES = ['Richmond', 'Fairfax', 'Norfolk', 'Roanoke']
N_CLASSES = 8


DPI = 600

# Row labels are wrapped to this many characters per line
ROW_LABEL_WIDTH = 22
ROW_LABEL_FONTSIZE = 25
LEG_FONT_SIZE = 22

# Color ramp for each energy type: (colormap name, lightest and darkest point of the ramp)
#   Blues starts at near-white (#f7fbff) and ends at dark blue (#08306b)
#   Greens is trimmed slightly at the light end so the first class reads as light green, not white
COLOR_RAMPS = {
    'heating': ('YlOrRd', 0.0, 1.0),
    'overall': ('Greens', 0.12, 1.0),
    'cooling': ('Blues', 0.0, 1.0),
}

# Settings for the two combined 3x3 figures
COMBINED_PANEL_WIDTH = 7          # inches per cell (the large overall map spans the full cell width)
COMBINED_ROW_LABEL_FONTSIZE = 22
COMBINED_COL_TITLE_FONTSIZE = 25
COMBINED_SMALL_TITLE_FONTSIZE = 15
COMBINED_LEG_FONT_SIZE = 15
SMALL_TITLES_ON_EVERY_ROW = False  # True = label 'Heating' / 'Cooling' in every cell, not just the top row

# 'sum'  = all households in the tract combined, in MWh
# 'mean' = the average household in the tract, in kWh
TRACT_STAT = 'sum'

# The source values are assumed to be in Wh
STAT_SETTINGS = {
    'sum': dict(divisor=1_000_000, unit='MWh', title='Tract', file_suffix='_tract_total'),
    'mean': dict(divisor=1_000, unit='kWh', title='Mean Household', file_suffix=''),
}
STAT = STAT_SETTINGS[TRACT_STAT]

ANNUAL_UNIT = f'Annual Energy Use ({STAT["unit"]}/Year)'
PEAK_UNIT = f'Energy Use on Worst Day ({STAT["unit"]}/Day)'

# (column prefix, figure title, legend title, number format, output name, color ramp)
SCENARIO_FIGURES = [
    ('sum_heating', 'Heating Energy Use', ANNUAL_UNIT, ',.0f', 'heating_grid', 'heating'),
    ('sum_overall', 'Overall Energy Use', ANNUAL_UNIT, ',.0f', 'total_grid', 'overall'),
    ('max_heating', 'Heating Energy Use on the Worst Heating Day', PEAK_UNIT, ',.1f', 'max_heating_grid', 'heating'),
    ('max_overall', 'Overall Energy Use on the Worst Overall-Energy Day', PEAK_UNIT, ',.1f', 'max_total_grid', 'overall'),
]

COOLING_FIGURES = [
    ('sum_cooling', 'Cooling Energy Use', ANNUAL_UNIT, ',.0f', 'cooling_row', 'cooling'),
    ('max_cooling', 'Cooling Energy Use on the Worst Cooling Day', PEAK_UNIT, ',.1f', 'max_cooling_row', 'cooling'),
]

# Combined 3x3 figures: (column prefix, figure title, unit, number format, output name)
COMBINED_FIGURES = [
    ('sum', 'Annual Energy Use', f'{STAT["unit"]}/Year', ',.0f', 'combined_annual_grid'),
    ('max', 'Energy Use on the Worst Day', f'{STAT["unit"]}/Day', ',.1f', 'combined_worst_day_grid'),
]


def read_energy(path):
    if path.endswith('.csv'):
        return pd.read_csv(path)
    return pd.read_parquet(path)


def make_cmap(ramp, n):
    """A discrete colormap with n classes from the named ramp in COLOR_RAMPS."""
    name, start, stop = COLOR_RAMPS[ramp]
    if name == 'YlOrRd':
        return ListedColormap(sns.color_palette('YlOrRd', n))  # unchanged from the original figures
    return ListedColormap(plt.get_cmap(name)(np.linspace(start, stop, n)))


def load_geography():
    """Returns the tracts, the cities, and a table of hid -> GEOID."""
    tracts = gpd.read_file(TRACTS_SHAPEFILE)

    cities = gpd.read_file(CITIES_SHAPEFILE)
    cities = cities[cities['NAME'].isin(RELEVANT_CITIES)]

    households = pd.read_csv(
        HOUSEHOLDS_CSV,
        usecols=['hid', 'residence_longitude', 'residence_latitude']
    )
    points = gpd.GeoDataFrame(
        households[['hid']],
        geometry=gpd.points_from_xy(
            households['residence_longitude'],
            households['residence_latitude']
        ),
        crs='EPSG:4269'  # CRS for census shapefiles
    )

    tracts = tracts.to_crs(points.crs)
    cities = cities.to_crs(points.crs)

    joined = gpd.sjoin(
        points, tracts[['GEOID', 'geometry']], how='inner', predicate='within'
    )

    return tracts, cities, pd.DataFrame(joined[['hid', 'GEOID']])


def tract_means(household_tracts, energy, ssp):
    """Returns the tract total (MWh) or household mean (kWh) for each energy column."""
    value_cols = [col for col in energy.columns if col != 'climate_key']

    repeated = energy['climate_key'].duplicated().sum()
    if repeated:
        print(f'WARNING {ssp}: {repeated:,} repeated climate_key rows')

    merged = household_tracts.merge(
        energy, left_on='hid', right_on='climate_key'
    )
    if merged.empty:
        raise ValueError(f'{ssp}: no hid values matched climate_key')

    print(
        f'{ssp}: {merged["hid"].nunique():,} of '
        f'{household_tracts["hid"].nunique():,} located households matched'
    )

    unmatched = household_tracts['hid'].nunique() - merged['hid'].nunique()
    if TRACT_STAT == 'sum' and unmatched:
        print(f'WARNING {ssp}: {unmatched:,} households have no energy data, so their tract totals are too low')

    return merged.groupby('GEOID')[value_cols].agg(TRACT_STAT) / STAT['divisor']


def compute_bins(means_by_ssp, columns):
    """Natural breaks across every panel in a figure, so colors are comparable."""
    values = pd.concat(
        [means[col] for means in means_by_ssp.values() for col in columns]
    ).dropna()

    np.random.seed(0)  # NaturalBreaks uses k-means, so keep the breaks repeatable
    return mapclassify.NaturalBreaks(values.to_numpy(), k=N_CLASSES).bins.tolist(), values.min()


def draw_panel(ax, tracts, cities, values, bins, cmap, label_cities=True,
               city_linewidth=1.0, tract_linewidth=0.1):
    mapped = tracts[['GEOID', 'geometry']].merge(
        values.rename('value'), left_on='GEOID', right_index=True, how='left'
    )

    # Plot class numbers with a fixed range. Without this, a panel that does not
    # reach the top class would stretch the palette and mismatch the legend.
    mapped['color_class'] = np.where(
        mapped['value'].isna(),
        np.nan,
        np.searchsorted(bins, mapped['value'], side='left').astype(float)
    )

    mapped.plot(
        column='color_class',
        cmap=cmap,
        vmin=0,
        vmax=len(bins) - 1,
        missing_kwds={'color': 'lightgrey'},
        ax=ax,
        edgecolor='black',
        linewidth=tract_linewidth
    )

    cities.plot(ax=ax, facecolor='none', edgecolor='darkred', linewidth=city_linewidth, zorder=3)

    if label_cities:
        labels = [
            (row['NAME'], row['geometry'].representative_point().coords[0])
            for _, row in cities.iterrows()
        ]
        labels.append(('Southwest Virginia', (-81.5, 37.0)))

        for text, coords in labels:
            ax.annotate(
                text,
                xy=coords,
                ha='center',
                va='center',
                fontsize=8,
                fontweight='bold',
                color='black',
                zorder=4,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.6)
            )

    ax.set_axis_off()


def legend_handles(bins, lowest, cmap, fmt):
    edges = [lowest] + bins
    handles = [
        Patch(
            facecolor=cmap(i),
            edgecolor='black',
            linewidth=0.3,
            label=f'{edges[i]:{fmt}} – {edges[i + 1]:{fmt}}'
        )
        for i in range(len(bins))
    ]
    handles.append(
        Patch(facecolor='lightgrey', edgecolor='black', linewidth=0.3, label='No data')
    )
    return handles


def map_aspect(tracts):
    minx, miny, maxx, maxy = tracts.total_bounds
    return (maxy - miny) / (maxx - minx) / np.cos(np.radians((miny + maxy) / 2))


def plot_figure(tracts, cities, means_by_ssp, rows, title, legend_title, fmt, output_name, ramp):
    """rows is a list of (row label or None, energy column)."""
    columns = [column for _, column in rows]
    bins, lowest = compute_bins(means_by_ssp, columns)
    cmap = make_cmap(ramp, len(bins))

    n_rows = len(rows)
    n_cols = len(means_by_ssp)

    # Size each row to the map's shape, so there are no large gaps between rows
    panel_width = 7
    panel_height = panel_width * map_aspect(tracts) + 0.6  # room for the column titles

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(panel_width * n_cols, panel_height * n_rows + 2.2),
        squeeze=False
    )

    for r, (row_label, column) in enumerate(rows):
        for c, (ssp, means) in enumerate(means_by_ssp.items()):
            ax = axes[r][c]
            draw_panel(ax, tracts, cities, means[column], bins, cmap)

            if r == 0:
                ax.set_title(ssp, fontsize=25, pad=10)
            if c == 0 and row_label:
                ax.text(
                    -0.03, 0.5,
                    textwrap.fill(row_label, ROW_LABEL_WIDTH),
                    transform=ax.transAxes,
                    ha='right',
                    va='center',
                    multialignment='right',
                    fontsize=ROW_LABEL_FONTSIZE
                )

    fig.suptitle(f'{STAT["title"]} {title}', fontsize=24)
    fig.legend(
        handles=legend_handles(bins, lowest, cmap, fmt),
        title=legend_title,
        loc='lower center',
        ncol=5,
        fontsize=LEG_FONT_SIZE,
        title_fontsize=LEG_FONT_SIZE + 2,
        frameon=False
    )

    bottom = 1.6 / fig.get_figheight()
    top = 1 - 0.9 / fig.get_figheight()
    fig.tight_layout(rect=(0.02, bottom, 1, top))

    fig.savefig(
        os.path.join(OUTPUT_DIR, f'{output_name}{STAT["file_suffix"]}.png'),
        dpi=DPI,
        bbox_inches='tight'
    )
    plt.close(fig)
    print(f'Saved {output_name}{STAT["file_suffix"]}.png')


def plot_combined(tracts, cities, means_by_ssp, prefix, title, unit, fmt, output_name):
    """3x3 grid (rows = adoption scenarios, columns = climates). Each cell holds a large
    overall map with smaller heating (left) and cooling (right) maps underneath.
    Each energy type has its own color ramp and its own bins, shared across all nine cells."""
    scenarios = list(SCENARIO_LABELS.items())
    ssps = list(means_by_ssp.keys())

    def column(var, scenario):
        return f'{prefix}_cooling' if var == 'cooling' else f'{prefix}_{var}_scenario{scenario}'

    styles = {}
    for var in ('overall', 'heating', 'cooling'):
        cols = list(dict.fromkeys(column(var, s) for s, _ in scenarios))
        bins, lowest = compute_bins(means_by_ssp, cols)
        styles[var] = dict(bins=bins, lowest=lowest, cmap=make_cmap(var, len(bins)))

    # Large map spans the cell width; each small map is half the width and so half the height
    aspect = map_aspect(tracts)
    cell_w = COMBINED_PANEL_WIDTH
    cell_h = cell_w * aspect * 1.5 + 0.9          # big + small maps, plus room for titles
    label_w = 3.2                                  # column of row labels on the left
    legend_h = 3.6
    title_h = 1.4
    fig_w = label_w + cell_w * len(ssps)
    fig_h = title_h + cell_h * len(scenarios) + legend_h

    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = GridSpec(
        len(scenarios), len(ssps) + 1, figure=fig,
        width_ratios=[label_w / cell_w] + [1] * len(ssps),
        left=0.01, right=0.99,
        top=1 - title_h / fig_h, bottom=legend_h / fig_h,
        wspace=0.04, hspace=0.12,
    )

    for r, (scenario, row_label) in enumerate(scenarios):
        label_ax = fig.add_subplot(outer[r, 0])
        label_ax.set_axis_off()
        label_ax.text(
            0.95, 0.5, textwrap.fill(row_label, ROW_LABEL_WIDTH),
            transform=label_ax.transAxes, ha='right', va='center',
            multialignment='right', fontsize=COMBINED_ROW_LABEL_FONTSIZE,
        )

        for c, ssp in enumerate(ssps):
            means = means_by_ssp[ssp]
            cell = GridSpecFromSubplotSpec(
                2, 2, subplot_spec=outer[r, c + 1],
                height_ratios=[2, 1], wspace=0.03, hspace=0.08,
            )
            ax_big = fig.add_subplot(cell[0, :])
            ax_heat = fig.add_subplot(cell[1, 0])
            ax_cool = fig.add_subplot(cell[1, 1])

            for ax, var, big in ((ax_big, 'overall', True), (ax_heat, 'heating', False), (ax_cool, 'cooling', False)):
                s = styles[var]
                draw_panel(
                    ax, tracts, cities, means[column(var, scenario)], s['bins'], s['cmap'],
                    label_cities=big,
                    city_linewidth=1.0 if big else 0.6,
                    tract_linewidth=0.1 if big else 0.05,
                )

            if r == 0:
                ax_big.set_title(ssp, fontsize=COMBINED_COL_TITLE_FONTSIZE, pad=10)
            if r == 0 or SMALL_TITLES_ON_EVERY_ROW:
                ax_heat.set_title('Heating', fontsize=COMBINED_SMALL_TITLE_FONTSIZE, pad=3)
                ax_cool.set_title('Cooling', fontsize=COMBINED_SMALL_TITLE_FONTSIZE, pad=3)

    fig.suptitle(f'{STAT["title"]} {title}: Overall (large), Heating and Cooling (small)',
                 fontsize=26, y=1 - 0.35 / fig_h)

    # One legend per energy type, side by side under the grid
    grid_left = label_w / fig_w
    centers = [grid_left + (1 - grid_left) * x for x in (1 / 6, 3 / 6, 5 / 6)]
    for x, var in zip(centers, ('overall', 'heating', 'cooling')):
        s = styles[var]
        fig.legend(
            handles=legend_handles(s['bins'], s['lowest'], s['cmap'], fmt),
            title=f'{var.capitalize()} ({unit})',
            loc='upper center', bbox_to_anchor=(x, (legend_h - 0.25) / fig_h),
            ncol=2, fontsize=COMBINED_LEG_FONT_SIZE,
            title_fontsize=COMBINED_LEG_FONT_SIZE + 2, frameon=False,
            columnspacing=1.0, handlelength=1.6,
        )

    fig.savefig(
        os.path.join(OUTPUT_DIR, f'{output_name}{STAT["file_suffix"]}.png'),
        dpi=DPI, bbox_inches='tight'
    )
    plt.close(fig)
    print(f'Saved {output_name}{STAT["file_suffix"]}.png')


def main():
    tracts, cities, household_tracts = load_geography()

    means_by_ssp = {
        ssp: tract_means(household_tracts, read_energy(path), ssp)
        for ssp, path in ENERGY_FILES.items()
    }

    # 3x3: rows are scenarios, columns are SSPs
    for prefix, title, legend_title, fmt, output_name, ramp in SCENARIO_FIGURES:
        rows = [
            (label, f'{prefix}_scenario{number}')
            for number, label in SCENARIO_LABELS.items()
        ]
        plot_figure(tracts, cities, means_by_ssp, rows, title, legend_title, fmt, output_name, ramp)

    # 1x3: cooling has no scenarios
    for column, title, legend_title, fmt, output_name, ramp in COOLING_FIGURES:
        plot_figure(tracts, cities, means_by_ssp, [(None, column)], title, legend_title, fmt, output_name, ramp)

    # Combined 3x3: overall (large) with heating and cooling (small) in each cell
    for prefix, title, unit, fmt, output_name in COMBINED_FIGURES:
        plot_combined(tracts, cities, means_by_ssp, prefix, title, unit, fmt, output_name)


if __name__ == '__main__':
    main()