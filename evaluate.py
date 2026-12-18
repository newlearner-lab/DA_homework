from pathlib import Path
import numpy as np
import pandas as pd
from SaliMali.fit import CACHE

ROOT = Path(__file__).resolve().parent
TASKS = [
    ("yearly", 1, 518, 4, "Tourism1/yearly_prediction.csv"),
    ("monthly", 12, 366, 24, "SaliMali/monthly_final.csv"),
    ("quarterly", 4, 427, 8, "SaliMali/quarterly_final.csv"),
]


def verify_predictions(columns, frequency, period, predictions):
    if period == 1:
        weights = pd.read_csv(ROOT / "Tourism1/weights.csv", index_col=0).loc[columns]
        components = np.load(ROOT / "Tourism1/components.npy")
        expected = np.maximum(
            0, np.einsum("ij,jik->ik", weights.values[:, 2:], components)
        )
    else:
        weights = pd.read_csv(ROOT / "SaliMali/weights.csv")
        selected = weights.loc[weights.frequency == frequency, "weight"].values
        forecasts = []
        for column in columns:
            with np.load(CACHE / f"{column}.npz") as run:
                forecasts.append(run["forecasts"])
        forecasts = np.stack(forecasts)
        weighted = np.einsum("i,sih->sh", selected, forecasts[:, :4])
        expected = (weighted + np.median(forecasts, axis=1)) / 2
        if period == 12:
            expected[:, 12:] = expected[:, :12] * 1.04
    np.testing.assert_allclose(predictions, expected, rtol=1e-9, atol=1e-7)


def evaluate():
    output = ROOT / "report_work"
    output.mkdir(exist_ok=True)
    rows, details = [], []
    for frequency, period, count, horizon, filename in TASKS:
        train = pd.read_csv(ROOT / "data" / f"{frequency}_in.csv")
        test = pd.read_csv(ROOT / "data" / f"{frequency}_oos.csv")
        saved = pd.read_csv(ROOT / filename)
        offset = 2 if period == 1 else 3
        if not train.columns.equals(test.columns) or not train.columns.equals(
            saved.columns
        ):
            raise ValueError(f"{frequency} 序列编号或顺序有误")
        history = [
            train[col].iloc[offset : offset + int(train[col].iloc[0])].to_numpy(float)
            for col in train
        ]
        actual = test.iloc[offset:].values.T
        predicted = saved.values.T
        if actual.shape != (count, horizon) or predicted.shape != actual.shape:
            raise ValueError(f"{frequency} 数据维度有误")
        verify_predictions(train.columns, frequency, period, predicted)
        scale = np.array(
            [abs(values[period:] - values[:-period]).mean() for values in history]
        )
        complete = [
            np.append(values, future) for values, future in zip(history, actual)
        ]
        full_scale = np.array(
            [abs(values[period:] - values[:-period]).mean() for values in complete]
        )
        if not (
            np.all(actual > 0) and np.all(scale > 0) and np.all(np.isfinite(predicted))
        ):
            raise ValueError(f"{frequency} 请检查数据有效性")
        errors = abs(actual - predicted)
        scaled = errors / scale[:, None]
        scores = scaled.mean(axis=1)
        yearly = scaled.reshape(count, -1, period).mean(axis=2)
        full = errors.mean(axis=1) / full_scale
        if period == 1:
            baseline = np.array([values[-1] for values in history])
            naive = abs(actual - baseline[:, None]).mean(axis=1) / full_scale
            pd.DataFrame(
                {"Naive": naive, "Baker_approx": full}, index=train.columns
            ).to_csv(ROOT / "Tourism1/by_series.csv")
        rows.append(
            [
                frequency,
                count,
                actual.size,
                scores.mean(),
                np.median(scores),
                (scores < 1).sum(),
                100 * (errors / actual).mean(),
                full.mean(),
                *yearly.mean(axis=0),
            ]
        )
        details.extend(
            [frequency, col, denominator, score, *parts]
            for col, denominator, score, parts in zip(train, scale, scores, yearly)
        )
    summary = pd.DataFrame(
        rows,
        columns="频率 序列数 预测点数 历史尺度MASE 中位数 低于1的条数 MAPE百分数 完整尺度MASE 第一年 第二年 第三年 第四年".split(),
    )
    summary.to_csv(output / "final_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        details, columns="频率 编号 历史尺度 MASE 第一年 第二年 第三年 第四年".split()
    ).to_csv(output / "detail_scores.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    evaluate()
