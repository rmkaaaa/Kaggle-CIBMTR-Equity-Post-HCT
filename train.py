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
