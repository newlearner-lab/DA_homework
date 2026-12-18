from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.ticker import StrMethodFormatter
from PIL import Image
import numpy as np
import pandas as pd

work = Path(__file__).resolve().parent
root = work.parent
dest = work / "figs"
dest.mkdir(exist_ok=True)
proof = work / "qa"
proof.mkdir(exist_ok=True)
blue, red, green = "#1F56D8", "#D62728", "#2CA02C"
steel, gray, grid = "#5B8FD9", "#333333", "#CCCCCC"
colors = [blue, red, green]
width = 16 / 2.54
mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 9.5,
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.75,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.linestyle": "--",
        "grid.color": grid,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.75,
        "legend.frameon": True,
        "legend.edgecolor": "#D9D9D9",
        "legend.framealpha": 0.95,
        "legend.fancybox": False,
        "legend.fontsize": 8.6,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }
)


def save(fig, name):
    fig.savefig(dest / (name + ".pdf"))
    path = dest / (name + ".png")
    fig.savefig(path, dpi=600)
    with Image.open(path) as preview:
        preview.thumbnail((820, 1000))
        preview.save(proof / (name[:4] + ".png"))
    plt.close(fig)


tasks = [
    ("yearly", 1, "Y1", "Tourism1/yearly_prediction.csv"),
    ("monthly", 12, "m1", "SaliMali/monthly_final.csv"),
    ("quarterly", 4, "q1", "SaliMali/quarterly_final.csv"),
]


def series_chart(forecast):
    fig, axes = plt.subplots(3, figsize=(width, 5.65 if forecast else 5.22))
    fig.subplots_adjust(
        left=0.15,
        right=0.965,
        top=0.87 if forecast else 0.936,
        bottom=0.10,
        hspace=0.86,
    )
    for index, (axis, (freq, period, key, file)) in enumerate(zip(axes, tasks)):
        if not forecast and not index:
            key = "Y3"
        skip = 2 if period == 1 else 3
        raw = pd.read_csv(root / "data" / (freq + "_in.csv"))[key]
        values = raw.iloc[skip : skip + int(raw.iloc[0])].to_numpy(float)
        axis.grid(True)
        axis.tick_params(length=2, pad=3)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        label = ["(a)  年度", "(b)  月度", "(c)  季度"][index]
        axis.set_xlabel(label + "序列 " + key)
        if forecast:
            actual = (
                pd.read_csv(root / "data" / (freq + "_oos.csv"))[key]
                .iloc[skip:]
                .to_numpy(float)
            )
            pred = pd.read_csv(root / file)[key].to_numpy()
            steps = np.arange(1, len(pred) + 1)
            past = values[-max(7, period) :]
            axis.axvspan(0.5, steps[-1] + 0.5, color="#F5F5F5", zorder=-1)
            for edge in [0.5, steps[-1] + 0.5]:
                axis.axvline(edge, ls="--", color="black", lw=0.7)
            axis.plot(
                np.arange(1 - len(past), 1),
                past,
                "o-",
                color=gray,
                label="历史观测",
                ms=3,
            )
            axis.plot(steps, actual, "o-", color=blue, label="实际值", ms=3.6)
            axis.plot(steps, pred, "s--", color=red, label="预测值", ms=3)
            ticks, names = [
                ([-6, -4, -2, 0, 2, 4], range(1983, 1994, 2)),
                (
                    [-11, -6, 1, 6, 12, 18, 24],
                    "1991.08 1992.01 1992.08 1993.01 1993.07 1994.01 1994.07".split(),
                ),
                (
                    [-6, -3, 0, 2, 4, 6, 8],
                    "1991Q1 1991Q4 1992Q3 1993Q1 1993Q3 1994Q1 1994Q3".split(),
                ),
            ][index]
            axis.set_xticks(ticks, names)
            axis.set_xlim(0.35 - len(past), steps[-1] + 0.8)
            axis.margins(y=0.12)
            if index == 2:
                axis.annotate(
                    "末值待核实",
                    (8, actual[-1]),
                    xytext=(4.1, 2600),
                    bbox=dict(fc="white", ec="none", pad=0.5),
                    arrowprops=dict(arrowstyle="->", color=gray),
                )
                axis.set_yticks([0, 5000, 10000, 15000, 20000])
                axis.set_ylim(0, 20500)
        else:
            if index:
                values = values[9 * period : 13 * period]
                axis.set_xticks(
                    np.arange(4) * period + (period - 1) / 2, range(1988, 1992)
                )
                for year in range(1, 4):
                    axis.axvline(year * period - 0.5, color=gray, ls=":", lw=0.7)
                peaks = (
                    np.argmax(values.reshape(4, period), axis=1) + np.arange(4) * period
                )
                labels = [
                    f"{pos%period+1}月" if period == 12 else f"Q{pos%period+1}"
                    for pos in peaks
                ]
            else:
                axis.set_xticks(range(0, 31, 5), range(1973, 2004, 5))
                peaks = [np.argmax(values)]
                labels = [str(1973 + peaks[0]) + " 年"]
            axis.plot(values, "o-", color=blue, ms=2.2, lw=1.0)
            axis.set_ylim(0, values.max() * 1.42)
            axis.set_xlim(-0.55, len(values) - 0.45)
            for pos, name in zip(peaks, labels):
                axis.annotate(
                    name,
                    (pos, values[pos]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center" if index else "right",
                    fontsize=8.6,
                )
    if forecast:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.supylabel("需求量（原始单位）", x=0.003, fontsize=9)

    save(fig, "fig7_forecast_actual" if forecast else "fig1_raw_series")


def errors():
    details = pd.read_csv(root / "report_work/detail_scores.csv")
    summary = pd.read_csv(root / "report_work/final_scores.csv").set_index("频率")
    fig, (left, right) = plt.subplots(1, 2, figsize=(width, 2.75))
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.25, top=0.94, wspace=0.43)
    names = ["年度", "月度", "季度"]
    for index, (freq, *_) in enumerate(tasks):
        sample = details.loc[details.频率 == freq, "MASE"]
        row = summary.loc[freq]
        assert len(sample) == row.序列数 and np.isclose(sample.mean(), row.历史尺度MASE)
        years = row.loc["第一年":"第四年"].dropna()
        left.plot(
            range(1, len(years) + 1),
            years,
            ["o-", "s--", "^-."][index],
            color=colors[index],
            label=names[index],
            ms=[5, 6, 4][index],
            lw=1.5,
        )
        right.scatter(
            index + 1 + np.random.default_rng(index).uniform(-0.22, 0.22, len(sample)),
            sample,
            s=6,
            alpha=0.28,
            color=colors[index],
            linewidths=0,
        )
        box = right.boxplot(
            sample,
            showfliers=False,
            positions=[index + 1],
            widths=0.53,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.3),
            flierprops=dict(marker="o", ms=2, markeredgecolor=gray, alpha=0.6),
        )
        box["boxes"][0].set(
            facecolor=mpl.colors.to_rgba(colors[index], 0.16), edgecolor="black"
        )
        right.plot(
            index + 1,
            sample.mean(),
            "D",
            color=red,
            ms=4,
            label="均值" if not index else None,
        )
    assert sum(details.MASE > 8) == 19
    right.axhline(1, color=green, ls="--", lw=1, label="MASE = 1")
    right.set(ylim=(0, 8), yticks=range(0, 9, 2))
    right.set_xticks([1, 2, 3], names)
    left.set(xticks=[1, 2, 3, 4], ylim=(1, 3.8), xlabel="预测年度\n(a) 分年平均 MASE")
    left.set_ylabel("平均 MASE")
    right.set_ylabel("单序列 MASE")
    right.set_xlabel("序列频率\n(b) 单序列 MASE 分布")
    left.grid(True)
    right.grid(axis="y", alpha=0.4)
    left.legend(loc="upper left", handlelength=1.3, labelspacing=0.2)
    right.legend(
        loc="upper right",
        ncol=2,
        columnspacing=0.6,
        handlelength=1.1,
        handletextpad=0.35,
    )
    save(fig, "fig5_error_distribution")


def weights():
    data = pd.read_csv(root / "Tourism1/weights.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.7))
    fig.subplots_adjust(left=0.125, right=0.98, bottom=0.25, top=0.81, wspace=0.33)
    axes[0].set_ylabel("归一化权重")

    def logistic(score, cap):
        return cap / (1 + np.exp(-6 * (score - 0.2)))

    domain = np.linspace(0, 1, 301)
    for axis, model, other, cap, limit, title in zip(
        axes,
        ["OLS", "WLS"],
        ["WLS", "OLS"],
        [0.125, 0.5],
        [0.5, 0.125],
        ["(a)  OLS", "(b)  EWLS"],
    ):
        scores = data["R2_" + model]
        fixed = logistic(data["R2_" + other].median(), limit)
        raw = logistic(domain, cap)
        axis.scatter(
            scores,
            data[model],
            s=10,
            alpha=0.55,
            color=steel,
            label="样本序列",
            linewidths=0,
        )
        axis.plot(
            domain, raw / (1 + raw + fixed), color="black", lw=1.2, label="中位参考线"
        )
        point = scores.Y1, data.loc["Y1", model]
        axis.scatter(*point, marker="*", s=36, color=red, zorder=5, label="Y1 实例")
        axis.text(
            0.34, 0.12, f"Y1 ({point[0]:.4f}, {point[1]:.2%})", transform=axis.transAxes
        )
        symbol = r"$R^2$" if model == "OLS" else r"$R_w^2$"
        axis.set_xlabel(symbol + "\n" + title + " 归一化权重")
        axis.set_yticks(np.arange(6) * 0.02 if model == "OLS" else np.arange(4) * 0.1)
        axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
        axis.set_ylim(0, data[model].max() * 1.1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    save(fig, "fig3_t1_weights")


def comparison():
    data = pd.read_csv(root / "Tourism1/by_series.csv")
    naive, blend = data.Naive, data.Baker_approx
    wins = blend < naive
    assert len(data) == 518 and wins.sum() == 331 and max(naive.max(), blend.max()) < 10
    assert not (blend == naive).any()
    fig, axis = plt.subplots(figsize=(width, 3.36))
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.16, top=0.86)
    axis.plot([0, 10], [0, 10], "--", lw=1, color="black", label="等误差线 (y = x)")
    axis.scatter(
        naive[wins],
        blend[wins],
        color=red,
        s=10,
        alpha=0.75,
        label="年度组合占优",
        edgecolors="none",
    )
    axis.scatter(
        naive[~wins],
        blend[~wins],
        color=steel,
        s=10,
        alpha=0.65,
        label="朴素法占优",
        edgecolors="none",
    )
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1], labels[1:] + labels[:1], loc="upper center", ncol=3
    )
    axis.text(
        9.8, 0.6, f"年度组合占优：{wins.sum()}/518 ({wins.mean():.2%})", ha="right"
    )
    idx = data.index[data.iloc[:, 0] == "Y1"].item()
    axis.annotate(
        "Y1",
        (naive[idx], blend[idx]),
        xytext=(0.35, 5.8),
        arrowprops=dict(arrowstyle="->", lw=0.7),
    )
    axis.set(xlim=(0, 10), ylim=(0, 10), xlabel="朴素法 MASE", ylabel="年度组合 MASE")

    save(fig, "fig6_model_comparison")


if __name__ == "__main__":
    series_chart(False)
    weights()
    errors()
    comparison()
    series_chart(True)
