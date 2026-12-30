import numpy as np
import pandas as pd

COLUMNS = (
    ["unit_number", "time_in_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

def load_cmapss(data_dir, dataset_id, rul_cap=125):
    train_df = pd.read_csv(
        f"{data_dir}/train_{dataset_id}.txt", sep=r"\s+", header=None, names=COLUMNS
    )
    test_df = pd.read_csv(
        f"{data_dir}/test_{dataset_id}.txt", sep=r"\s+", header=None, names=COLUMNS
    )
    rul_df = pd.read_csv(
        f"{data_dir}/RUL_{dataset_id}.txt", sep=r"\s+", header=None, names=["rul_gt"]
    )
    rul_df["unit_number"] = np.arange(1, len(rul_df) + 1)

    t_max = train_df.groupby("unit_number")["time_in_cycles"].transform("max")
    train_df["RUL"] = t_max - train_df["time_in_cycles"]

    test_df = test_df.merge(rul_df, on="unit_number", how="left")
    t_last = test_df.groupby("unit_number")["time_in_cycles"].transform("max")
    test_df["RUL"] = (t_last - test_df["time_in_cycles"]) + test_df["rul_gt"]
    test_df = test_df.drop(columns=["rul_gt"])

    if rul_cap is not None:
        train_df["RUL"] = train_df["RUL"].clip(lower=0, upper=rul_cap)
        test_df["RUL"] = test_df["RUL"].clip(lower=0, upper=rul_cap)

    return train_df, test_df
