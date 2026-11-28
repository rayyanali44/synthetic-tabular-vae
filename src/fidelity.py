import numpy as np
from scipy.stats import ks_2samp


def ks_mean(real, syn):
    return float(np.mean([ks_2samp(real[:, j], syn[:, j]).statistic
                          for j in range(real.shape[1])]))


def corr_diff(real, syn):
    """Mean absolute difference between the two correlation matrices."""
    return float(np.mean(np.abs(np.corrcoef(real, rowvar=False)
                                - np.corrcoef(syn, rowvar=False))))


def fidelity(real, syn):
    ks, cd = ks_mean(real, syn), corr_diff(real, syn)
    return {"ks": ks, "corr_diff": cd, "score": ks + cd}


def frac_outside(real, syn):
    return float(((syn < real.min(0)) | (syn > real.max(0))).mean())


def n_negative(syn):
    return int((syn < 0).sum())