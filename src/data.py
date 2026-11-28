from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "breast_cancer_wisconsin.csv"
SPLIT_SEED = 42  # fixed: the test set must never change

def load_raw():
    df = pd.read_csv(DATA_PATH)
    features = [c for c in df.columns if c not in ("target", "diagnosis")]
    return df[features], df["target"], features

def get_split():
    """Stratified 80/20 split with a fixed seed. Returns raw (unscaled) frames."""
    X, y, features = load_raw()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SPLIT_SEED
    )
    return X_train, X_test, y_train, y_test, features

def get_scaled_split():
    """Scaler is fit on the training set only, then applied to both."""
    X_train, X_test, y_train, y_test, features = get_split()
    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xte = scaler.transform(X_test)
    return Xtr, Xte, y_train.values, y_test.values, scaler, features