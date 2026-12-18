# 旅游需求预测 · Kaggle Tourism1 与 Tourism2

这个数据分析课程项目用 Python 预测年度、月度和季度旅游需求。给定 1,311 条长度不同的历史序列，程序一次生成 14,272 个样本外预测值，并逐期对照实际观测。年度任务预测未来 4 年，月度和季度任务各预测未来 2 年。

项目关注两个问题：长期趋势和近期变化指向不同方向时，如何分配模型权重？旅游旺季反复出现时，如何减少个别模型过度外推的影响？年度任务按每条序列的拟合优度组合三种预测，季节性任务将验证加权与多窗口中位数结合。

从 [run.py](run.py) 开始，依次运行预测、评估和绘图。原始竞赛数据需另行准备，仓库仅提供项目代码、依赖清单和使用说明。

## 项目结构

克隆仓库后可以看到以下 9 个文件。首次运行前，在根目录下新建 `data/`，放入下文列出的 6 个 CSV 文件。其余结果目录由程序自动创建。

```text
DA_homework/
├── README.md                    项目说明与运行指南
├── requirements.txt             Python 依赖及版本
├── .gitignore                   本地文件的 Git 忽略规则
├── run.py                       统一运行入口
├── evaluate.py                  样本外评分与组合结果核验
├── Tourism1/                    第一阶段 · 年度预测
│   └── baker.py                 搜索参数、拟合趋势、组合年度预测
├── SaliMali/                    第二阶段 · 月度和季度预测
│   ├── fit.py                   拟合基础模型并保存各窗口的预测
│   └── combine.py               计算模型权重并合成最终预测
└── paper/                       论文数据图
    └── plot_paper_figs_v4.py    绘制 5 张数据图
```

### 每个文件负责什么

| 文件 | 具体作用 |
|---|---|
| [README.md](README.md) | 项目首页。说明预测任务、数据格式、运行命令和论文结果，便于核对本地输出。 |
| [requirements.txt](requirements.txt) | 列出 Python 包及版本。NumPy 和 pandas 负责计算与数据读写，StatsForecast 提供季节模型，Matplotlib 和 Pillow 用于绘图与预览。 |
| [.gitignore](.gitignore) | 让 Git 忽略原始数据、虚拟环境、预测缓存、结果表、图像和论文文件。这些文件可以保存在本机。 |
| [run.py](run.py) | 按顺序调用各脚本。默认执行全部步骤，也可用 `predict`、`evaluate`、`plot` 单独运行某一步。若某一步报错，后续步骤停止。 |
| [Tourism1/baker.py](Tourism1/baker.py) | 读取年度历史数据，留出末四年，比较 4,320 组参数。选出一组公共参数后，用完整历史重新拟合，根据每条序列的拟合优度组合固定增长、普通回归和指数加权回归预测。 |
| [SaliMali/fit.py](SaliMali/fit.py) | 读取月度和季度历史数据，留出最后一年生成验证预测。再用四种历史长度生成未来两年的基础预测，按序列保存，供下一步组合。 |
| [SaliMali/combine.py](SaliMali/combine.py) | 读取历史数据和拟合缓存。路线 A 按验证误差倒数加权，路线 B 逐期取 13 个预测值的中位数。两路等权平均后，月度第二年用首年同期预测乘以 1.04，季度直接输出。 |
| [evaluate.py](evaluate.py) | 读取已保存的预测与实际值，检查序列编号和预测步数，再用基础预测与权重重算组合值。输出逐条误差、分组评分及年度朴素法对照结果。 |
| [paper/plot_paper_figs_v4.py](paper/plot_paper_figs_v4.py) | 读取原始序列、权重、预测和评分文件，生成历史走势、拟合优度与权重、误差分布、年度模型比较、预测与实际值对照五张图。 |

### 运行后到哪里找结果

下表中的路径均相对于项目根目录。`<频率>` 代表 `monthly` 或 `quarterly`，例如 `monthly_final.csv` 是月度最终预测。

| 路径 | 内容与用途 |
|---|---|
| `data/` | 手动放入的原始数据。预测阶段只读取历史文件，评分和预测对照图才会读取实际值文件。 |
| `Tourism1/validation.csv` | 每组候选参数及其平均验证 MASE，按误差升序排列。第一行数据给出选中的参数。 |
| `Tourism1/components.npy` | 三种年度模型各自的四年预测，供评分脚本核验加权计算。 |
| `Tourism1/weights.csv` | 每条年度序列的两个决定系数和三个模型的最终权重。列名 `WLS` 对应本文的指数加权回归。 |
| `Tourism1/yearly_prediction.csv` | 518 条序列的年度最终预测，每列 4 个值。 |
| `Tourism1/by_series.csv` | 评分后生成。按完整序列尺度列出朴素法和年度组合的逐条 MASE，用于绘制图 6。 |
| `SaliMali/runs/<缓存标识>/<序列编号>.npz` | 每条季节性序列的验证预测、13 路基础预测、窗口长度及拟合异常记录。 |
| `SaliMali/weights.csv` | 月度和季度分别计算的四个模型的平均验证 MASE 与路线 A 权重。 |
| `SaliMali/<频率>_global.csv` | 路线 A 的四模型加权预测。 |
| `SaliMali/<频率>_median.csv` | 路线 B 的逐期中位数预测。 |
| `SaliMali/<频率>_blend.csv` | 两条路线的等权平均值，保留月度第二年修正前的结果。 |
| `SaliMali/<频率>_final.csv` | 实际参与评分的最终预测。月度每列 24 个值，季度每列 8 个值。 |
| `report_work/final_scores.csv` | 三种频率的总体评分，包含两种尺度的 MASE、中位数和分年误差。 |
| `report_work/detail_scores.csv` | 每条序列的历史尺度、全期 MASE 和分年 MASE。可按编号查找 Y1、m1 或 q1。 |
| `paper/figs/`、`paper/qa/` | 前者保存矢量 PDF 和 600 DPI PNG，后者保存便于快速查看的缩略图。 |

## 运行环境

验证环境为 Windows、Python 3.12.7。在 PowerShell 中执行以下命令。

```powershell
git clone https://github.com/newlearner-lab/DA_homework.git
Set-Location DA_homework
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

从 [Tourism1](https://www.kaggle.com/competitions/tourism1/data) 和 [Tourism2](https://www.kaggle.com/competitions/tourism2/data) 取得竞赛数据，或使用课程提供的旅游预测压缩包。在根目录创建 `data/`，将原始文件直接放在该目录内，保留表头、有效长度与起始时间行。

| 频率 | 训练数据 | 样本外实际值 | 序列数 × 步数 |
|---|---|---|---:|
| 年度 | yearly_in.csv | yearly_oos.csv | 518 × 4 |
| 月度 | monthly_in.csv | monthly_oos.csv | 366 × 24 |
| 季度 | quarterly_in.csv | quarterly_oos.csv | 427 × 8 |

## 生成预测、评分和插图

```powershell
.\.venv\Scripts\python.exe run.py
```

首次运行需要拟合 793 条季节性序列，默认并行 4 个进程。内存有限时可先执行 `$env:TOURISM_WORKERS='2'`。中断后重跑可复用已完成的缓存。缓存目录按训练数据、拟合代码和依赖清单的哈希区分。需要强制重算时，先移走 `SaliMali/runs/`。如拟合失败，程序会记录并输出对应序列和异常，以季节朴素预测替代该次拟合。

也可以分步运行，便于检查预测与评分的边界。

```powershell
.\.venv\Scripts\python.exe run.py predict
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py plot
```

1. **预测**只读取三个 `*_in.csv`。各列按有效长度截取。输出 `Tourism1/yearly_prediction.csv`、`SaliMali/monthly_final.csv` 和 `SaliMali/quarterly_final.csv`，每列对应一条序列，每行对应一个预测步长。
2. **评分**由 `evaluate.py` 读取 `*_oos.csv`，核对列顺序、预测步数，并用基础预测和权重重算组合值。汇总和逐列结果分别写入 `report_work/final_scores.csv` 与 `report_work/detail_scores.csv`。
3. **绘图**由 `paper/plot_paper_figs_v4.py` 生成历史序列、年度权重、误差分布、模型比较及预测与实际对照五张图。矢量 PDF 和 600 DPI PNG 保存在 `paper/figs/`。中文标注使用宋体，英文与数字使用 Times New Roman。

## 方法与参数

- 年度模型 `Tourism1/baker.py` 将固定增长朴素法、普通最小二乘回归与指数加权最小二乘回归组合。每列末四年用于留出验证，验证分母使用整列历史。4,320 组参数中最低平均验证 MASE 为 2.0997，对应 ρ=0.5、两项回归上限 0.125 和 0.5、Logistic 参数 b=6、c=0.2。各列依据拟合优度单独定权，结果见 `Tourism1/weights.csv`。
- 季节模型 `SaliMali/fit.py` 使用季节朴素法、阻尼加性 Holt–Winters、AutoARIMA 和 AutoETS。末一年的留出验证使用更早的历史估计尺度。`SaliMali/combine.py` 按频率用验证 MASE 的倒数定权，再与四个历史窗口下 13 路预测的逐期中位数等权平均。月度第 13–24 个月取首年同期预测的 1.04 倍。
- 本项目借鉴 [Baker 与 Howard](https://doi.org/10.1016/j.ijforecast.2011.03.003) 和 [Brierley](https://doi.org/10.1016/j.ijforecast.2011.03.004) 的获奖方案并独立实现。年度 5.5% 和月度次年 4% 来自原作者的竞赛经验。搜索范围、倒数定权、等距窗口与等权融合采用本项目设定。

## 实验结果

MASE 越低表示误差越小。每条序列的平均绝对预测误差除以历史同期平均绝对变化量，再按频率等权平均。完整序列尺度仅在评估时把实际值接入分母，用于对照赛事资料。

| 频率 | 训练期历史尺度 MASE | 完整序列尺度 MASE | 历史尺度 MASE < 1 |
|---|---:|---:|---:|
| 年度 | 2.5872 | 2.1882 | 118/518 |
| 月度 | 1.3706 | 1.2972 | 132/366 |
| 季度 | 1.4897 | 1.3980 | 159/427 |

Y18 的历史末年与预测起始年份存在重叠，按原顺序配对。q1、q2 的末期实际值分别与 m1、m2 的末值相同，成因待核实。主结果保留这些记录。仅在汇总时剔除相应序列，年度和季度历史尺度 MASE 分别为 2.5731 和 1.4821。
