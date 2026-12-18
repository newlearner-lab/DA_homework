"""Freeze predictions without reading oos files."""

from fit import ROOT, CACHE, TASKS, series, np, pd


def combine():
    summaries = []
    for name, m in TASKS:
        hist = series(name)
        losses = []
        paths = []
        for col, y in hist:
            with np.load(CACHE / f"{col}.npz") as run:
                if run["issues"].size:
                    print(col, run["issues"])
                denom = np.abs(y[m:-m] - y[: -2 * m]).mean()
                assert denom > 0
                losses.append(np.abs(run["validation"] - y[-m:]).mean(axis=1) / denom)
                paths.append(run["forecasts"])
        scores = np.mean(losses, axis=0)
        weights = (1 / scores) / sum(1 / scores)
        print(name, scores, weights)
        for method, error, weight in zip(
            ["seasonal_naive", "damped_HW", "auto_ARIMA", "auto_ETS"], scores, weights
        ):
            summaries.append([name, method, error, weight])
        forecasts = np.array(paths)
        assert forecasts.shape == (len(hist), 13, 2 * m)
        global_mean = np.einsum("i,sih->sh", weights, forecasts[:, :4, :])
        local = np.median(forecasts, axis=1)
        blend = (global_mean + local) / 2
        final = blend.copy()
        # Author explicitly describes replacement of months 13-24.
        if m == 12:
            final[:, m:] = 1.04 * final[:, :m]
        for label, values in [
            ("global", global_mean),
            ("median", local),
            ("blend", blend),
            ("final", final),
        ]:
            assert np.isfinite(values).all() and values.min() >= 0
            pd.DataFrame(values.T, columns=[col for col, y in hist]).to_csv(
                ROOT / f"{name}_{label}.csv", index=False
            )
    pd.DataFrame(
        summaries, columns=["frequency", "model", "validation_MASE", "weight"]
    ).to_csv(ROOT / "weights.csv", index=False)


if __name__ == "__main__":
    combine()
