"""Stage 1: 13-column integer-coded UCI Adult. All binning/grouping rules are learned on TRAIN only
(learning them on test, or on train+test, would leak test information into the pipeline)."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from prepare_adult import load, edu_group, marital_group  # Phase 1 loaders, reused unchanged

COLS13 = ["age", "workclass", "education", "marital", "occupation", "relationship", "race",
          "sex", "capgain", "caploss", "hours", "country", "income"]
DOMAIN_WIDE = [5, 4, 4, 3, 7, 5, 5, 2, 2, 2, 3, 2, 2]
RACE, SEX, INCOME = 6, 7, 12

WORK = {"Private": 0, "Self-emp-not-inc": 1, "Self-emp-inc": 1, "Federal-gov": 2, "State-gov": 2,
        "Local-gov": 2, "Without-pay": 3, "Never-worked": 3}
REL = {"Husband": 0, "Wife": 1, "Own-child": 2, "Not-in-family": 3, "Unmarried": 4, "Other-relative": 4}


def encode_wide(df, occ_top, races):
    out = pd.DataFrame()
    out["age"] = pd.cut(df["age"], [0, 24, 34, 44, 59, 200], labels=False, right=True)
    out["workclass"] = df["workclass"].map(WORK)
    out["education"] = df["education"].map(edu_group)
    out["marital"] = df["marital-status"].map(marital_group)
    out["occupation"] = df["occupation"].map({o: i for i, o in enumerate(occ_top)}).fillna(6)
    out["relationship"] = df["relationship"].map(REL)
    out["race"] = df["race"].map({r: i for i, r in enumerate(races)}).fillna(len(races) - 1)
    out["sex"] = (df["sex"] == "Male").astype(int)
    out["capgain"] = (df["capital-gain"] != 0).astype(int)
    out["caploss"] = (df["capital-loss"] != 0).astype(int)
    out["hours"] = pd.cut(df["hours-per-week"], [0, 34, 45, 200], labels=False, right=True)
    out["country"] = (df["native-country"] != "United-States").astype(int)
    out["income"] = (df["income"] == ">50K").astype(int)
    assert not out.isna().any().any(), "NaN after encoding (unmapped category?)"
    return out.astype(int)[COLS13]


def main():
    train = load(str(ROOT / "data" / "adult.data"), 0)
    test = load(str(ROOT / "data" / "adult.test"), 1)
    occ_top = train["occupation"].value_counts().index[:6].tolist()  # TRAIN only
    races = sorted(train["race"].unique())
    assert len(races) == 5
    out_dir = HERE / "data"
    out_dir.mkdir(exist_ok=True)
    for name, df in [("train", train), ("test", test)]:
        enc = encode_wide(df, occ_top, races)
        for c, d in zip(COLS13, DOMAIN_WIDE):
            assert enc[c].min() >= 0 and enc[c].max() < d, (name, c)
        enc.to_csv(out_dir / f"adult_wide_{name}.csv", index=False, encoding="utf-8")
        print(name, enc.shape)


if __name__ == "__main__":
    main()
