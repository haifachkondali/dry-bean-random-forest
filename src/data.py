import os
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE = DATA_DIR / "dry_bean_cache.csv"


def download():
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=602)
    df = dataset.data.features.copy()
    df["Class"] = dataset.data.targets.iloc[:, 0].values
    return df


def read_local_file():
    csv_file = DATA_DIR / "Dry_Bean_Dataset.csv"
    excel_file = DATA_DIR / "Dry_Bean_Dataset.xlsx"
    if csv_file.exists():
        return pd.read_csv(csv_file)
    if excel_file.exists():
        return pd.read_excel(excel_file)
    raise FileNotFoundError("Download failed and data/Dry_Bean_Dataset.csv or .xlsx was not found.")


def load_dataframe():
    if CACHE.exists():
        return pd.read_csv(CACHE)
    try:
        df = download()
    except Exception as error:
        print(f"Download failed ({error}), trying a local file")
        df = read_local_file()
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def load_dry_bean(test_size=0.2, random_state=42):
    df = load_dataframe()
    feature_names = [c for c in df.columns if c != "Class"]
    X = df[feature_names].to_numpy(dtype=float)
    class_names, y = np.unique(df["Class"].to_numpy(), return_inverse=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, feature_names, list(class_names)
