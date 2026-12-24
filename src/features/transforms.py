import numpy as np
import pandas as pd

from config import FEATURE_COLUMNS


def _history_to_tier(history: pd.Series) -> pd.Series:
    bins = [-np.inf, 100.0, 200.0, 350.0, 500.0, 750.0, 1000.0, np.inf]
    labels = [1, 2, 3, 4, 5, 6, 7]
    return pd.cut(history, bins=bins, labels=labels, right=False).astype(int)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["recency"] = df["recency"].astype(int)
    out["log_history"] = np.log1p(df["history"].astype(float))
    out["raw_history"] = df["history"].astype(float)
    out["spend_velocity"] = np.round(out["raw_history"] / np.maximum(13 - out["recency"], 1), 4)
    out["bought_mens_past"] = df["mens"].astype(int)
    out["bought_womens_past"] = df["womens"].astype(int)
    out["bought_both_categories"] = ((out["bought_mens_past"] == 1) & (out["bought_womens_past"] == 1)).astype(int)
    out["is_newbie"] = df["newbie"].astype(int)
    out["channel_web"] = (df["channel"] == "Web").astype(int)
    out["channel_phone"] = (df["channel"] == "Phone").astype(int)
    out["channel_multichannel"] = (df["channel"] == "Multichannel").astype(int)
    out["zip_urban"] = (df["zip_code"] == "Urban").astype(int)
    out["zip_suburban"] = (df["zip_code"] == "Suburban").astype(int)
    out["zip_rural"] = (df["zip_code"] == "Rural").astype(int)
    out["history_tier"] = _history_to_tier(out["raw_history"])
    return out[FEATURE_COLUMNS]
