"""Offline checks for three input signals. Does not model the grid."""
import numpy as np
from load_signals import generate_ai_datacenter_signal, generate_baseline_signal


def ratios(x):
    variances = x.var(axis=0, ddof=1)
    var_ratio = x.sum(axis=1).var(ddof=1) / variances.sum()
    return np.sqrt(var_ratio), var_ratio


def compare(seeds=20):
    for name, func, params in [
            ("OU", generate_baseline_signal, {}),
            ("AI p=0", generate_ai_datacenter_signal, {"p_sync": 0}),
            ("AI p=0.4", generate_ai_datacenter_signal, {"p_sync": 0.4})]:
        values = []
        for seed in range(seeds):
            x = func(20000, 0.01, seed=seed, **params)
            values.append(ratios(x[5000:])[1])
        print(f"{name:10} variance ratio (min / median / max), n={seeds}:",
              np.round(np.percentile(values, [0, 50, 100]), 4))


if __name__ == "__main__":
    compare()
