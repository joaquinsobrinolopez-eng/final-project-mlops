"""Loading and splitting of the dataset (only used for training)."""

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = ["wk_file", "wk_rank", "wr_file", "wr_rank", "bk_file", "bk_rank"]


def load_data(path="data/krkopt.data"):
    """Return the six coordinates as numbers and the target (1 = draw)."""
    df = pd.read_csv(path, header=None, names=FEATURES + ["outcome"])
    for col in ["wk_file", "wr_file", "bk_file"]:
        df[col] = df[col].map(lambda letter: ord(letter) - ord("a") + 1)
    y = (df["outcome"] == "draw").astype(int)
    return df[FEATURES], y


def split_data(x, y):
    """Split into 80% development and 20% test, keeping the draw rate."""
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)