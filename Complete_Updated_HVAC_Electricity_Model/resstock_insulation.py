"""Wall and roof/ceiling insulation by ResStock custom region (CR) and home age.

    python resstock_insulation.py [STATE]        prints the tables (default VA)

Files, in EnergyModeling_InputFiles/Insulation/Insulation:
  Insulation Ceiling.tsv   attic type x region x age -> insulation of the attic floor
  Insulation Roof.tsv          attic type -> insulation of the roof itself
  Insulation Wall.tsv          region x age x wall type -> wall insulation

A state's region comes from ResStock Location_Region.tsv (one region per state)
VA is CR08.

The digital twin knows neither the attic type nor the wall type, so both are summed out:

Top of the house (ROOF_INSULATION_R). ResStock puts the insulation in one of two places, by attic type:
  vented or unvented attic:                 roof "Unfinished, Uninsulated", insulation from the ceiling file
  finished attic / cathedral, or no attic:  ceiling "None", insulation from the roof file ("Finished, R-..")
So each attic type gives one distribution of R-values for the top of the house. These are weighted by how common
the attic type is in that region and age (the ceiling file's sampling_probability) and added, which leaves one row
per region and age.

Walls (WALL_INSULATION_R): wood, steel, brick and concrete rows are weighted by sampling_probability the same way
("Void" has weight 0). R-value is the insulation level ("R-11" maps to 11).

Ages are based on the RECS column "YEARMADERANGE": 1 = before 1950 (ResStock "<1940" and "1940s", weighted), 2 = 1950s ...... 7 = 2000s,
8 and 9 = 2010s. 

Uninsulated is R-2 for the roof and R-3 for walls.
"""
import re
import sys

import numpy as np
import pandas as pd

ROOT = "/project/bii_nssac/EnergyModelling/HeatPump"
FOLDER = ROOT + "/EnergyModeling_InputFiles/Insulation/Insulation"
CEILING = FOLDER + "/Insulation Ceiling (1).tsv"
ROOF = FOLDER + "/Insulation Roof.tsv"
WALL = FOLDER + "/Insulation Wall.tsv"
REGIONS = ROOT + "/Energy_Model_Complete/python_energy_model/nssac_energy/resources/resstock/Location_Region.tsv"
UNINSULATED_ROOF_R, UNINSULATED_WALL_R = 2, 3
AGES = {1: ["<1940", "1940s"], 2: ["1950s"], 3: ["1960s"], 4: ["1970s"], 5: ["1980s"], 6: ["1990s"],
        7: ["2000s"], 8: ["2010s"], 9: ["2010s"]}
WEIGHT = "sampling_probability"
# ResStock rounds to 2 decimals, so a row can add up to 0.99 or 1.01.  within this it is rescaled to 1 \w a tolerance
TOLERANCE = 0.02


def adds_up(p):
    return abs(float(p.sum()) - 1.0) <= TOLERANCE


def read(path):
    # "None" is an attic type here, not a missing value
    return pd.read_csv(path, sep="\t", comment="#", keep_default_na=False, na_values=[""])


def options(table):
    return [c for c in table.columns if c.startswith("Option=")]


def r_value(option, uninsulated):
    found = re.search(r"R-(\d+)", option)
    if found:
        return int(found.group(1))
    if "Uninsulated" in option:
        return uninsulated
    raise ValueError(f"no R-value in {option!r}")


def as_r_values(probabilities, uninsulated):
    """{option: probability} -> Series R-value -> probability, rescaled to add up to 1."""
    out = {}
    for option, p in probabilities.items():
        if p > 0:
            r = r_value(option, uninsulated)
            out[r] = out.get(r, 0.0) + float(p)
    out = pd.Series(out, dtype=float)
    return out / out.sum()


def region_of(state):
    table = read(REGIONS)
    row = table[table["Dependency=State"] == state.upper()]
    if len(row) != 1:
        raise ValueError(f"no ResStock region for state {state!r}")
    p = row[options(table)].iloc[0].astype(float)
    if not np.isclose(p.max(), 1.0):
        raise ValueError(f"{state} is split between ResStock regions: {p[p > 0].to_dict()}")
    return p.idxmax()[len("Option="):]


def _collapse(rows, distribution):
    """rows of one region; distribution(row) -> Series R -> probability. {age: (R-values, probabilities)}."""
    out = {}
    for age, labels in AGES.items():
        part = rows[rows["Dependency=Vintage"].isin(labels)]
        weights = part[WEIGHT].astype(float)
        if len(part) == 0 or weights.sum() <= 0:
            raise ValueError(f"no ResStock rows for ages {labels}")
        total = pd.Series(dtype=float)
        for weight, (_, row) in zip(weights, part.iterrows()):
            if weight > 0:
                total = total.add(weight * distribution(row), fill_value=0.0)
        total = total[total > 0].sort_index() / total.sum()
        out[age] = (total.index.to_numpy(dtype=int), total.to_numpy())
    return out


def roof_table(region):
    ceiling, roof = read(CEILING), read(ROOF).set_index("Dependency=Geometry Attic Type")
    rows = ceiling[ceiling["Dependency=Location Region"] == region]
    if not len(rows):
        raise ValueError(f"region {region} is not in {CEILING}")
    ceiling_options, roof_options = options(ceiling), options(roof)
    in_attic = "Option=Unfinished, Uninsulated"

    def top_of_house(row):
        attic = row["Dependency=Geometry Attic Type"]
        on_floor = row[ceiling_options].astype(float)
        on_roof = roof.loc[attic, roof_options].astype(float)
        if not (adds_up(on_floor) and adds_up(on_roof)):
            raise ValueError(f"probabilities of {attic}, {region} do not add up to 1")
        if on_floor["Option=None"] == 1 and on_roof[in_attic] == 0:          # insulation is in the roof
            return as_r_values(on_roof, UNINSULATED_ROOF_R)
        if on_floor["Option=None"] == 0 and on_roof[in_attic] == 1:          # insulation is on the attic floor
            return as_r_values(on_floor.drop("Option=None"), UNINSULATED_ROOF_R)
        raise ValueError(f"attic type {attic!r} has insulation both or neither in the roof and the attic floor")

    return _collapse(rows, top_of_house)


def wall_table(region):
    wall = read(WALL)
    rows = wall[wall["Dependency=Location Region"] == region]
    if not len(rows):
        raise ValueError(f"region {region} is not in {WALL}")
    wall_options = options(wall)

    def insulation(row):
        p = row[wall_options].astype(float)
        if not adds_up(p):
            raise ValueError(f"wall probabilities do not add up to 1: {region} {row['Dependency=Vintage']}")
        return as_r_values(p, UNINSULATED_WALL_R)

    return _collapse(rows, insulation)


def draw(table, ages, rng=np.random):
    """One R-value per home with np.random.choice, home by home (one random number each, in order)."""
    return np.array([rng.choice(table[age][0], p=table[age][1]) for age in ages])


if __name__ == "__main__":
    state = sys.argv[1] if len(sys.argv) > 1 else "VA"
    region = region_of(state)
    for name, table in (("roof/ceiling", roof_table(region)), ("wall", wall_table(region))):
        print(f"\n{state} ({region}) {name}: YEARMADERANGE -> R-value: probability (mean R)")
        for age, (values, p) in table.items():
            pairs = ", ".join(f"R{v}: {q:.3f}" for v, q in zip(values, p))
            print(f"  {age}: {pairs}  (mean {np.dot(values, p):.1f})")
