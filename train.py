from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

DATA = Path("data")
SEED = 51


def read(name):
    df = pd.read_csv(DATA / f"{name}.csv")
    if not df.ID.is_unique:
        raise ValueError("Duplicate ID")
    return df


def validate(df):
    if not df.efs.isin([0, 1]).all() or not df.efs_time.gt(0).all():
        raise ValueError("Invalid outcome")
    if df.race_group.isna().any():
        raise ValueError("Missing evaluation group")


def split(df):
    keys = df.race_group + ":" + df.efs.astype(str)
    return train_test_split(df, test_size=.2, random_state=SEED, stratify=keys)


def comparable(time, event):
    a = time[:, None]
    b = time[None, :]
    return event[:, None] & ((a < b) | ((a == b) & ~event[None, :]))
