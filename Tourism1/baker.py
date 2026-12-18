from pathlib import Path
import os, itertools
import pandas as pd
import numpy as np

os.chdir(Path(__file__).resolve().parent)
a = pd.read_csv("../data/yearly_in.csv")
ids = a.columns
xs = [a[c].iloc[2 : 2 + int(a[c].iloc[0])].to_numpy(float) for c in ids]
assert len(xs) == 518 and all(
    len(x) == n and np.isfinite(x).all() for x, n in zip(xs, a.iloc[0])
)
h = np.arange(1, 5)


def fit(x, rho):
    t = np.arange(1 - len(x), 1, dtype=float)
    w = rho ** (-t)
    w /= w.sum()
    mt = w @ t
    mx = w @ x
    b = (w * (t - mt)) @ (x - mx) / (w @ ((t - mt) ** 2))
    v = w @ ((x - mx) ** 2)
    r = 1 - w @ ((x - mx - b * (t - mt)) ** 2) / v if v > 0 else 0
    return mx + b * (h - mt), np.clip(r, 0, 1)


def features(hist, rho):
    p = np.array([x[-1] * 1.055**h for x in hist])
    f = [fit(x, r) for r in [1, rho] for x in hist]
    return np.stack(
        [p, *np.array([v for v, r in f]).reshape(2, len(hist), 4)]
    ), np.array([r for v, r in f]).reshape(2, len(hist))


def blend(f, ao, aw, b, c):
    p, r = f
    w = np.vstack(
        [np.ones(r.shape[1]), np.array([[ao], [aw]]) / (1 + np.exp(-b * (r - c)))]
    )
    w /= w.sum(axis=0)
    return np.maximum(0, (w[:, :, None] * p).sum(axis=0)), w


def scale(hist, y=None):
    z = hist if y is None else [np.r_[x, v] for x, v in zip(hist, y)]
    d = np.array([np.abs(np.diff(x)).mean() for x in z])[:, None]
    assert (d > 0).all()
    return d


def train():
    hist = [x[:-4] for x in xs]
    y = np.stack([x[-4:] for x in xs])
    d = scale(hist, y)
    grid = []
    for rho in [0.5, 0.65, 0.75, 0.85, 0.9, 0.95]:
        f = features(hist, rho)
        for par in itertools.product(
            [0.125, 0.25, 0.5, 1, 2, 4],
            [0.125, 0.25, 0.5, 1, 2, 4],
            [3, 6, 12, 24],
            [0.2, 0.4, 0.6, 0.8, 0.9],
        ):
            pred, _ = blend(f, *par)
            grid.append([np.mean(abs(y - pred) / d), rho, *par])
    tab = pd.DataFrame(
        grid, columns=["validation_MASE", "rho", "a_ols", "a_wls", "b", "c"]
    ).sort_values("validation_MASE")
    tab.to_csv("validation.csv", index=False)
    print(tab.head(3))
    _, rho, *par = min(grid)
    f = features(xs, rho)
    pred, w = blend(f, *par)
    pd.DataFrame(pred.T, columns=ids).to_csv("yearly_prediction.csv", index=False)
    pd.DataFrame(
        np.vstack([f[1], w]).T,
        index=ids,
        columns=["R2_OLS", "R2_WLS", "growth", "OLS", "WLS"],
    ).to_csv("weights.csv")
    np.save("components.npy", f[0])


if __name__ == "__main__":
    train()
