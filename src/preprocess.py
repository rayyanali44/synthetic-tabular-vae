import numpy as np
from sklearn.preprocessing import StandardScaler, QuantileTransformer


class Preprocessor:
    """kind: 'standard' | 'log_standard' | 'quantile'. Always fit on training rows only."""

    def __init__(self, kind="standard"):
        self.kind = kind

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.kind == "standard":
            self.sc = StandardScaler().fit(X)
        elif self.kind == "log_standard":
            self.sc = StandardScaler().fit(np.log1p(X))
        elif self.kind == "quantile":
            self.sc = QuantileTransformer(
                n_quantiles=min(200, len(X)), output_distribution="normal",
                random_state=0).fit(X)
        else:
            raise ValueError(self.kind)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.kind == "log_standard":
            X = np.log1p(X)
        return self.sc.transform(X)

    def inverse_transform(self, Z):
        X = self.sc.inverse_transform(Z)
        if self.kind == "log_standard":
            X = np.expm1(X)
        return X