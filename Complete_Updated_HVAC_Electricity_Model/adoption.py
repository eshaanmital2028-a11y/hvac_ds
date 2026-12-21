"""Which Virginia homes have a heat pump, from Adoption/best_random_forest_virginia.joblib.

    python adoption.py          (or: sbatch adoption.sbatch)

Writes heat_pump_homes_va.parquet next to this file: hid, fips, p_heatpump, heatpump (0 or 1).

Every home keeps the random number it was given in Adoption/ten_seed_model_RF.ipynb (seed 100, same households in
the same order), and has a heat pump when this forest's probability beats that number. So a home's answer differs
from the saved one only if the new probability falls on the other side of its number.

The number has to be taken from the notebook's own run home by home: numpy draws none for a probability of exactly
0, so flipping the coins again with different probabilities would hand later homes each other's numbers.

It also reports how the forest compares with the saved results in the household file.
"""
import joblib
import numpy as np
import pandas as pd
import hvac_model as m

MODEL = m.ROOT + "/Adoption/best_random_forest_virginia.joblib"
# the households with the notebook's ten probabilities and its draws
HOUSEHOLDS = "/scratch/hub3nm/Energy_Use_digital_twin/virginia_synthetic_households_full_results.csv"
SEEDS = list(range(101, 111))
ASSIGNMENT_SEED = 100
DUMMIES = ["TYPEHUQ", "KOWNRENT", "UATYP10", "HOUSEHOLDER_RACE", "FUELHEAT"]
NUMBERS = ["YEARMADERANGE", "BEDROOMS", "NHSLDMEM", "HDD65", "CDD65", "ELEC_PRICE_STATE_AVG", "MONEYPY"]


def features(homes, names):
    """The model's columns; "TYPEHUQ_2" means TYPEHUQ == 2. HDD65 and CDD65 stand in for the 30-year ones."""
    homes = homes.rename(columns={"HDD65": "HDD30YR_PUB", "CDD65": "CDD30YR_PUB"})
    columns = {}
    for name in names:
        source, _, value = name.rpartition("_")
        columns[name] = homes[name] if name in homes else homes[source] == int(float(value))
    return pd.DataFrame(columns)


def their_numbers(saved):
    """(which forest, 0-9; the probability it gave; the home's random number) from the notebook's random stream.

    saved: the ten probability columns. A home has a heat pump exactly when its number is below its probability
    (numpy's coin reads the draw from the top up to probability 0.5 and from the bottom above it; the number here
    is turned accordingly).
    """
    n = len(saved)
    rng = np.random.default_rng(ASSIGNMENT_SEED)
    which = rng.integers(0, len(SEEDS), size=n)
    used = saved[np.arange(n), which].astype(float)
    drawn = used > 0                                   # no number was drawn for a probability of exactly 0
    u = np.zeros(n)
    u[drawn] = rng.random(int(drawn.sum()))
    spare = np.random.default_rng([ASSIGNMENT_SEED, 1]).random(n)        # for the homes that never had one
    return which, used, np.where(drawn, np.where(used <= 0.5, 1 - u, u), spare)


def main():
    model = joblib.load(MODEL)
    names = list(model.feature_names_in_)
    print(f"model: {type(model).__name__}, {model.n_estimators} trees, max depth {model.max_depth}, "
          f"min samples per leaf {model.min_samples_leaf}, max features {model.max_features:.3f}, "
          f"random_state {model.random_state}, {len(names)} inputs")

    saved_columns = [f"p_heatpump_seed_{s}" for s in SEEDS]
    homes = pd.read_csv(HOUSEHOLDS, usecols=["hid", "STCOFIPS", "heatpump_pred_final", "sampled_iteration"]
                        + DUMMIES + NUMBERS + saved_columns)
    saved = homes[saved_columns].to_numpy(dtype=np.float32)
    n = len(homes)

    which, used, number = their_numbers(saved)
    same_forest = np.mean(which + 1 == homes["sampled_iteration"])
    same_result = np.mean((number < used) == homes["heatpump_pred_final"])
    print(f"\n{n} homes. The notebook's numbers with its own probabilities give the saved forest choice for "
          f"{100 * same_forest:.3f}% and the saved heat pump result for {100 * same_result:.3f}% of homes")
    if same_forest < 1 or same_result < 0.99999:
        raise SystemExit("the notebook's draws were not recovered; nothing written")

    model.n_jobs = -1
    x = features(homes, names)
    forest = model.predict_proba(x)[:, list(model.classes_).index(1)].astype(np.float32)
    print("\nnew forest against each of the ten saved probability columns (difference per home):")
    for i, s in enumerate(SEEDS):
        gap = np.abs(forest - saved[:, i])
        print(f"  seed {s}: mean {gap.mean():.5f}, largest {gap.max():.5f}, identical {100 * np.mean(gap < 1e-6):.2f}%")
    print(f"mean probability: new forest {forest.mean():.4f}, saved ten {saved.mean():.4f}")

    p, heatpump = forest, (number < forest).astype(np.int8)
    theirs = homes["heatpump_pred_final"].to_numpy()
    print(f"\nheat pump homes: new forest {100 * heatpump.mean():.2f}%, saved results {100 * theirs.mean():.2f}%, "
          f"same answer for {100 * np.mean(heatpump == theirs):.2f}% of homes")

    out = m.HEAT_PUMP_HOMES
    pd.DataFrame({"hid": homes["hid"].astype("int64"), "fips": homes["STCOFIPS"].astype("int32"),
                  "p_heatpump": p, "heatpump": heatpump}).to_parquet(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
