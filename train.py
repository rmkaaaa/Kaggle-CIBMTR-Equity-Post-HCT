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


def concordance(df, risk):
    mask = comparable(df.efs_time.to_numpy(), df.efs.to_numpy(bool))
    if not mask.any():
        raise ValueError("No comparable pairs")
    i, j = np.nonzero(mask)
    r = np.asarray(risk)
    return np.mean((r[i] > r[j]) + .5 * (r[i] == r[j]))


def grouped(df, risk):
    groups = df.assign(risk=np.asarray(risk)).groupby("race_group")
    return pd.Series({key: concordance(g, g.risk) for key, g in groups})


def metric(scores):
    return scores.mean() - scores.std(ddof=0)


def hazard(df):
    counts = df.groupby("efs_time").efs.agg(["size", "sum"])
    at_risk = counts["size"][::-1].cumsum()[::-1]
    return (counts["sum"] / at_risk).cumsum()


def target(df):
    return -df.efs_time.map(hazard(df))


def features(df):
    return df.drop(columns=["ID", "efs", "efs_time", "race_group", "ethnicity"],
                   errors="ignore").copy()


def encode(train, future):
    x, z = features(train), features(future)
    cats = list(x.select_dtypes("object"))
    for col in cats:
        labels = x[col].dropna().unique()
        for frame in (x, z):
            codes = pd.Categorical(frame[col], categories=labels).codes
            frame[col] = np.where(codes < 0, np.nan, codes)
    return x, z, cats


def fit(x, y, z, cats, leaves=12):
    model = HistGradientBoostingRegressor(categorical_features=cats, max_iter=140,
                                          learning_rate=.06, max_leaf_nodes=leaves,
                                          min_samples_leaf=45, l2_regularization=6,
                                          early_stopping=False, random_state=SEED)
    return model.fit(x, y).predict(z)


def candidates(train, future):
    yield "constant", np.zeros(len(future))
    yield "age", future.age_at_hct.fillna(train.age_at_hct.median()).to_numpy()
    x, z, cats = encode(train, future)
    binary = fit(x, train.efs, z, cats)
    yield "event", binary
    y = target(train)
    shallow = fit(x, y, z, cats)
    yield "hazard", shallow
    deep = fit(x, y, z, cats, leaves=24)
    yield "wide", deep
    ranks = pd.DataFrame(dict(binary=binary, shallow=shallow, deep=deep)).rank(pct=True)
    yield "blend", ranks.mean(axis=1).to_numpy()


def evaluate(train, valid):
    results = {key: grouped(valid, pred) for key, pred in candidates(train, valid)}
    groups = pd.DataFrame(results)
    summary = pd.DataFrame({"mean": groups.mean(), "std": groups.std(ddof=0),
                            "score": groups.apply(metric)})
    return groups, summary


def submit(test, pred):
    sample = read("sample_submission")
    if not sample.ID.equals(test.ID) or not np.isfinite(pred).all():
        raise ValueError("Invalid IDs or risk scores")
    sample["prediction"] = pred
    sample.to_csv("submission.csv", index=False)


def main():
    df, test = read("train"), read("test")
    validate(df)
    groups, scores = evaluate(*split(df))
    groups.to_csv("groups.csv", float_format="%.6f")
    scores.to_csv("scores.csv", float_format="%.6f")
    best = scores.score.idxmax()
    print(scores, best)
    submit(test, next(p for key, p in candidates(df, test) if key == best))


if __name__ == "__main__":
    main()
