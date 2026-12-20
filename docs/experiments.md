# 第五章实验复现操作手册

[回到首页看源码](../README.md) · [首次安装](setup.md) · [论文原表和实验日志](../records/README.md)

**在 `run.py` 所在的文件夹打开终端。** Windows 在文件夹地址栏输入 `powershell` 后回车，Linux 在该目录打开终端。以下命令一次复制一行。Linux 若只有 `python3`，把命令开头的 `python` 改为 `python3`。

| 想做什么 | 从哪开始 |
|---|---|
| 核对某一项论文结果 | 点下表的实验，运行第一步。无须权重、显卡或安装训练依赖 |
| 在自己的显卡上训练 | 先看 [安装与检查](setup.md)，再看该实验第二步。先用一轮试跑 |
| 手里已有模型 | 直接看对应实验的权重放置说明。A3 先预演，确认显示“直接推理”再运行 |

<a id="contents"></a>

## 实验目录

| 点击跳转 | 复算命令 | 成功标志 |
|---|---|---|
| [01　数据检查与分组](#exp01) | `python run.py replay --table 5-1` | 16 / 16 |
| [02　主实验](#exp02) | `python run.py replay --table 5-3` | 80 / 80 |
| [03　编码方法对照](#exp03) | `python run.py replay --table 5-4` | 10 / 10 |
| [04　接入阶段与结构消融](#exp04) | `python run.py replay --table 5-5` | 22 / 22 |
| [05　征象对照与提取耗时](#exp05) | `python run.py replay --table 5-6` | 10 / 10 和 20 / 20 |
| [06　软外环与汇聚对照](#exp06) | `python run.py replay --table 5-7` | 10 / 10 |
| [07　跨主干迁移](#exp07) | `python run.py replay --table 5-8` | 80 / 80 |
| [08　病例可视化](#exp08) | 用随附数组绘图 | 两张 PNG |

**全部复算**用 `python run.py replay`，应显示 `Total: 248`。每次生成新的 `runs/replay_时间戳/`。程序会计算全章的逐图结果，`--table` 选择显示哪些核对项。一次只看一张表时，不用先跑其他表。

想看**每一个数如何计算**，用 `python tools/trace_tables.py` 从归档指标导出全部计算明细，或直接打开 [原计算明细](../records/计算明细/)。要复核自己刚刚复算的那一批记录，见 [结果统计](#new-results)。

---

<a id="exp01"></a>

## 01　数据检查与分组｜表 5-1、5-2

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/01_实验设置与分组/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-1（无需权重）

```bash
python run.py replay --table 5-1
```

**成功标志**　终端显示 `5-1 16 / 16`。打开终端“逐图重算输出”后面的文件夹，看 `samples.csv`。只核对论文结果，完成这一步即可。

[表 5-1 原表](../records/tables/5-1.csv) · [逐项计算过程](../records/计算明细/表5-1_计算明细.csv)

### 第二步　检查随附数据

在根目录依次输入。这里只读数据，不训练，不需要权重。

```bash
python run.py check-data
python tools/cutoff.py data/busbra/train_auxiliary_masks.csv
```

第一条检查图像、掩膜、清单和逐图记录的对应关系。最后应显示 **2968 幅图像**。第二条核对训练集的 1303 幅图像、744 名患者及患者加权中位数。低占比组使用同一未舍入界值。

| 清单 | 全部图像 | 低占比图像 | 其中恶性 |
|---|---:|---:|---:|
| [BUS-BRA 测试集](../data/busbra/test.csv) | 381 | 203 | 38 |
| [BUSI](../data/busi/external.csv) | 645 | 342 | 58 |
| [BrEaST](../data/breast/external.csv) | 252 | 152 | 43 |
| [OASBUD](../data/oasbud/external.csv) | 196 | 142 | 70 |

**表 5-2** 记录训练设置，直接对照 [表 5-2](../records/tables/5-2.csv)、[整图训练配置](../src/validation1214/src/protocol.json) 和 [实际环境](../records/environments.csv)。没有单独的 `--table 5-2` 命令。

如果校验失败，先看报错指向哪个清单或文件，对照 [数据说明](../data/README.md) 补齐。随附数据已经划分，直接使用，不要重新随机划分。


---

<a id="exp02"></a>

## 02　主实验｜表 5-3

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/02_主结果/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-3（无需权重）

```bash
python run.py replay --table 5-3
```

**成功标志**　终端显示 `5-3 80 / 80`。打开终端“逐图重算输出”后面的文件夹，看 `table-5-3.csv`。只核对论文结果，完成这一步即可。

[表 5-3 原表](../records/tables/5-3.csv) · [逐项计算过程](../records/计算明细/表5-3_计算明细.csv)

打开这次输出的 `table-5-3.csv`，检查 BUS-BRA 的 Oring 行，AUROC 应为 **0.7942**。

### 第二步　先跑一个模型，确认环境

先完成 [环境安装](setup.md)。示例只跑 A3 的重复一。即使你已经有权重，也先看下面这张表。

| 你的情况 | `runs/main/A3_重复一/` 里应有什么 | 预演时应显示 |
|---|---|---|
| 从零开始 | 目录不存在或为空 | 从头训练 |
| 已经训练完成 | 配套的 `best.pth`、`inference.json` | 直接推理 |
| 只有本工程的最佳检查点 | `best.pth`，同时保留原验证集 | 验证集定阈值后推理 |
| 训练中断 | 保留原运行目录，含 `best.pth` 和 `last.pth`，尚无 `inference.json` | 断点续训 |

先预演。下面这条只判断路径和运行方式，不加载权重。

```bash
python run.py --model A3 --repeat 1 --device cuda --all-tests --plan
```

**如果你有权重却看到“从头训练”，先停下。** 检查文件是否多套了一层文件夹。权重若保存在 `saved/main/A3_重复一/`，在预演和正式命令末尾都加 `--work saved/main`。不必复制大文件。只使用来源可信、结构匹配的本工程检查点。

确认运行方式后，执行这一条：

```bash
python run.py --model A3 --repeat 1 --device cuda --all-tests
```

没有权重且想先试一轮时，第一次在命令末尾加 `--stop-after 1`。看到保存轮末检查点后，再运行上面原命令续训。试跑一轮还不会生成完整测试结果。

**看哪里**　默认训练记录在 `runs/main/A3_重复一/history.jsonl`。预测在 `runs/predict/A3_重复一/时间戳/`，依次打开 `busbra`、`busi`、`breast`、`oasbud` 下的 `images/image_predictions.csv` 和 `images/metrics.json`。使用自定义 `--work` 时，`predict` 与所选 `main` 并列。这里的时间戳是程序自动创建的目录名。

### 第三步　把 R 和 A3 都跑完

```bash
python run.py --model both --repeat all --device cuda --all-tests --plan
python run.py --model both --repeat all --device cuda --all-tests
```

逐项检查预演列出的六个任务，再执行第二行。`both` 指 R 和 A3，`all-tests` 指四个数据集。已有完整文件的任务直接推理，缺少文件的任务可能启动训练。只要一个模型时，用 `--model R` 或 `--model A3`，只选一次重复时用 `--repeat 1`、`2` 或 `3`。

### 第四步　做 B4 和 Oring

| 想得到的结果 | 还需要的输入 | 继续操作 |
|---|---|---|
| B4 | 同次 A3 的特征缓存，或已训练的定位及征象评分模型与测试缓存 | [定位、拟合和留出集推理](#b4) |
| Oring | 同次 A3、B4、冻结参数、区域特征与配套清单 | [病灶与软外环评分](#oring) |

**当前无权重目录能直接启动到 R、A3 整图训练。** 随附四个影像数据集，未附上表中的原冻结工程和特征缓存。当前没有把新 A3 逐图 CSV 自动转换成这些中间文件的命令。只持有 A3 的 `best.pth` 时，可以完成 A3 推理，不能据此得到 B4、Oring。

#### 已有完整原外测工程时

先完成 [冻结评分及内部测试](#oring)。BrEaST 需要原 `validate18/incoming/` 中的 TCIA 文件及对应冻结数据，OASBUD 需要 `extern24/incoming/images/` 以及 `frozen/` 下的清单、来源和排除记录。两者都要能访问原冻结模型与校验文件。仅有根目录 `data/` 中的图像可用于上面的 R、A3 路线。

先指定融合目录。PowerShell 用 `$env:ROOT17="src/validation1214/fusion17"`，Linux 用 `export ROOT17=src/validation1214/fusion17`。保留前一步设置的其他环境变量。然后依次执行：

```bash
python src/validation1214/validate18/run18.py
python src/validation1214/validate18/evaluate18.py
python src/validation1214/extern24/run24.py
python src/validation1214/extern24/evaluate24.py
```

检查两个工程各自的 `frozen/` 与评估输出。缺少来源文件或校验不符时停止，不能用其他重复实验的缓存替代。

### 第五步　分清你刚得到的结果

- **历史论文表**由第一步生成。每个数据集分别算三次，再对同一模型的同一指标取均值。
- **自己训练的结果**保存在 `runs/predict/`。单次 `metrics.json` 针对输入清单，尚未按论文低占比条件筛选。具体统计见 [新预测与历史复算](#new-results)。再次执行第一步不会读取刚训练的模型。


---

<a id="exp03"></a>

## 03　编码方法对照｜表 5-4

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/03_编码对照与消融/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-4（无需权重）

```bash
python run.py replay --table 5-4
```

**成功标志**　终端显示 `5-4 10 / 10`。打开终端“逐图重算输出”后面的文件夹，看 `data.csv` 的逐次结果。只核对论文结果，完成这一步即可。

[表 5-4 原表](../records/tables/5-4.csv) · [逐项计算过程](../records/计算明细/表5-4_计算明细.csv)

结果对照：A3 的平均 AP **0.3831**、平均 AUROC **0.6920**。在本次 `data.csv` 里筛选 `tab = 54`，就能看到每次的结果。

### 第二步　需要自己训练对照模型时

原训练脚本使用 Linux 文件锁，需要 **Linux + CUDA**。先完成 [环境安装](setup.md)。已有四个对照的完整任务目录时跳到第三步。没有权重时逐行执行：

```bash
python run.py doctor --device cuda
python run.py check-data
python tools/stage.py encoders --repeat 1
python tools/stage.py encoders --repeat 2
python tools/stage.py encoders --repeat 3
```

每次依次训练 CBAM、CoordAtt、AFF、串行适配。在 [src/compare1218](../src/compare1218/) 下查看各任务的 `history.jsonl`、`best.pth`、`inference.json` 和 `DONE.json`。中断后保留原目录，再运行同一行。本文 A3 复用 [主实验](#exp02) 的模型。

### 第三步　有完整原模型和缓存时统一推理

对照任务目录保留原目录名及 `DONE.json`，放在 `src/compare1218/` 或其 `incoming/` 下。原推理程序还需要 R、A1、A2、A3 的历史模型、`src/medmambaMAE/data/` 原清单及图像、`src/compare1218/qc/` 校验缓存。仅有第二步的新权重时，缺少这些输入，不能直接完成统一推理。

```bash
python src/compare1218/encoder.py
```

查看 `src/compare1218/encoder/` 下的验证、内部测试、外部测试预测数组。汇总见 [完整原工程统计](#archive)。


---

<a id="exp04"></a>

## 04　接入阶段与结构消融｜表 5-5

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/03_编码对照与消融/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-5（无需权重）

```bash
python run.py replay --table 5-5
```

**成功标志**　终端显示 `5-5 22 / 22`。打开终端“逐图重算输出”后面的文件夹，看 `data.csv` 的逐次结果。只核对论文结果，完成这一步即可。

[表 5-5 原表](../records/tables/5-5.csv) · [逐项计算过程](../records/计算明细/表5-5_计算明细.csv)

打开本次输出的 `data.csv`，筛选 `tab = 55`。A3 的平均 AP 应为 **0.3826**，平均 AUROC 应为 **0.6918**。

### 第二步　选择一个配置试跑

完成 [环境安装](setup.md) 后，先用“仅第三阶段”举例。`S3` 是结构名，`--repeat 1` 表示重复一。

```bash
python run.py --model S3 --repeat 1 --all-tests --device cuda --plan
```

- **没有权重**，预演显示“从头训练”，按第三步运行。
- **已有权重**，把 `best.pth` 和对应的 `inference.json` 放入 `runs/main/S3_重复一/`。预演应显示“直接推理”。只有配套最佳检查点时会先用验证集确定阈值。
- **训练中断**，保留原目录中的 `best.pth`、`last.pth` 和日志，尚未生成 `inference.json` 时会续训。更多情况见 [检查点放置示例](#exp02)。

### 第三步　输入训练或推理命令

只做 S3 重复一时，运行下面一行：

```bash
python run.py --model S3 --repeat 1 --all-tests --device cuda
```

做其他配置时只替换 `S3`。例如复现“仅空间分支”，把它换成 `A0`。

| 论文配置 | 命令中的模型名 |
|---|---|
| 原始 ResNet-18 | `R` |
| 仅第二、仅第三、仅第四阶段 | `S2`、`S3`、`S4` |
| 第二与第四、第三与第四阶段 | `S24`、`S34` |
| 局部卷积、仅空间分支 | `C1`、`A0` |
| 等权融合、全图共享门控 | `A2`、`Gshare` |
| 第二与第三阶段双分支 | `A3` |

**整张表都要跑时**，用以下两行替代上面的单次命令。第一行列出 11 种配置各 3 次的计划。第二行会依次执行，缺少检查点的任务会开始训练。

```bash
python run.py --model all --repeat all --all-tests --device cuda --plan
python run.py --model all --repeat all --all-tests --device cuda
```

### 第四步　找到新结果

- 训练记录示例为 `runs/main/S3_重复一/history.jsonl`。
- 在 `runs/predict/S3_重复一/` 打开本次时间目录。查看 `busbra/images/image_predictions.csv` 和 `busi/images/image_predictions.csv`。
- `--all-tests` 还会产生另两个外部集的预测。表 5-5 仅使用 BUS-BRA 和 BUSI。按 [低占比组统计说明](#new-results) 处理新预测。先对每个数据集的各次 AP、AUROC 分别平均，再对两个数据集等权平均。不要直接平均四个清单的 `metrics.json`。


---

<a id="exp05"></a>

## 05　征象对照与提取耗时｜表 5-6a、5-6b

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/04_十四项征象与耗时/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-6a、5-6b（无需权重）

```bash
python run.py replay --table 5-6
```

**成功标志**　两张表共 30 项通过。打开终端“逐图重算输出”后面的文件夹，看 `data.csv` 的逐次结果。

[表 5-6a 原表](../records/tables/5-6a.csv) · [逐项计算过程](../records/计算明细/表5-6a_计算明细.csv) · [表 5-6b 原表](../records/tables/5-6b.csv) · [逐项计算过程](../records/计算明细/表5-6b_计算明细.csv)

终端应分别显示 `5-6a 10 / 10`、`5-6b 20 / 20`。两张表的“本文十四项”均应为平均 AP **0.4077**、平均 AUROC **0.7070**。只需复算某一张时，单独运行其中一行：

```bash
python run.py replay --table 5-6a
python run.py replay --table 5-6b
```

表 5-6a 用十四项或九项的平均 AP 减去表 5-4 的 A3 平均 AP。表 5-6b 用各方法平均耗时除以十四项平均耗时。以上命令重算的是 [原 CPU 计时记录](../records/timing.csv) 的均值和倍数，每种方法 120 条有效记录。到这里即可核对论文结果。

<a id="b4"></a>
### 第二步　获得 B4 定位器与十四项评分

**先查看手中有什么文件。**

| 已有材料 | 从哪里开始 |
|---|---|
| 仅有当前无权重文件夹 | 先按 [主实验](#exp02) 训练 A3。若没有配套的 A3 特征缓存，停在此处 |
| 有 A3 最佳模型和同次训练、验证缓存 | 按下方“拟合 B4”操作 |
| 已有 B4 的 `classifier.pth`、`result.json` 和同次测试缓存 | 跳到“留出集推理” |
| 已有四个划分的核验通过的区域缓存 | 跳到第四步 |

**拟合 B4。** 以重复一为例，准备 `runs/main/A3_重复一/best.pth` 和 `private/morph/重复一/` 下的 `train.pth`、`val.pth`。工程没有自动导出这套特征缓存的命令，逐图分数不能替代缓存。各次输入对应好后执行：

```bash
python tools/stage.py features --repeat 1
python tools/stage.py features --repeat 2
python tools/stage.py features --repeat 3
```

成功后在 `src/` 下本次任务的 `morph/morph_dynamic/` 里找 `classifier.pth`、`result.json`。

**留出集推理。** 以下示例约定重复一的 `classifier.pth` 和 `result.json` 放在 `saved/B4/重复一/` 下，`test.pth` 放在 `private/morph/重复一/`。若沿用上一步目录，把 `--runs` 后面的路径换成查到的 `morph_dynamic` 文件夹。`--out` 对应的文件夹须尚未创建。

```bash
python src/morph/scripts/train_local_morphology.py heldout --cache private/morph/重复一 --runs saved/B4/重复一 --out runs/b4-test/重复一 --device cuda
```

打开 `runs/b4-test/重复一/` 查看基线表、局部评分表和阈值结果。这一步检查单次患者级评分，表 5-6 还需要下面的同区域逐图对照。

<a id="qc"></a>
### 第三步　为各方法准备同一批预测区域

需要原 A3、B4 的配套目录、`src/medmambaMAE/data/` 清单与影像、`src/validation1214/sameregion25/frozen/` 下的原始核验数组及 JSON。路径由 [extract.py](../src/compare1218/extract.py) 和 [audit.py](../src/compare1218/audit.py) 读取。新训练的模型与原冻结参数校验值不同，不要混用两次结果。原工程齐全时运行：

```bash
python src/compare1218/extract.py
python src/compare1218/audit.py
```

在 `src/compare1218/qc/` 中检查训练、验证、内部测试、外部测试各目录是否有 `qc.npz`、`ok.json` 和 `verified.json`。缺任一划分时先补齐，不要进入下一步。

### 第四步　提取并拟合各方案

在独立的 [分析环境](../configs/analysis-requirements.txt) 中安装影像组学依赖。还需要 [原基础数据目录](../src/compare1218/audit.py) 及 [拟合脚本](../src/compare1218/fittrad.py) 读取的参考参数。仅有归档表格，请使用第一步。

```bash
python -m pip install -r configs/analysis-requirements.txt -r configs/radiomics-requirements.txt
python src/compare1218/traditional.py 04
python src/compare1218/traditional.py 05
python src/compare1218/traditional.py 09
python src/compare1218/fittrad.py 04 05 09
```

`04` 为九项与十四项，`05` 为 Guo，`09` 为 Magnuska。提取后检查 `src/compare1218/features/` 的 `OK.json`，拟合后检查 `src/compare1218/fitted/` 的 `DONE.json`、`.joblib` 和各划分预测。已有完整预测时跳过拟合；只有 `.joblib` 时该入口不会自动切换成只推理。

### 第五步　只有想测自己电脑的耗时时才执行

[计时程序](../tools/bench56.py) 还读取 `private/逐图复算输入.csv`、`src/validation1214/extern24/frozen/lock.json`、区域缓存和各方案原特征。准备好后在新工作副本运行，避免覆盖此前的同名计时文件。

```bash
python tools/bench56.py ours
python tools/bench56.py rad
```

查看根目录 `ours_timing.csv`、`rad_timing.csv`，按方法检查有效记录。机器负载和 CPU 会影响耗时。保留 [论文首测记录](../records/timing.csv) 原样。


---

<a id="exp06"></a>

## 06　软外环与汇聚对照｜表 5-7

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/05_软外环与汇聚/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-7（无需权重）

```bash
python run.py replay --table 5-7
```

**成功标志**　终端显示 `5-7 10 / 10`。打开终端“逐图重算输出”后面的文件夹，看 `data.csv` 的逐次结果。只核对论文结果，完成这一步即可。

[表 5-7 原表](../records/tables/5-7.csv) · [逐项计算过程](../records/计算明细/表5-7_计算明细.csv)

复算结果中，B4、Oring 的平均 AP 分别为 **0.4087、0.4593**。打开 `data.csv` 时请筛选 `tab = 58`，这是原统计程序为表 5-7 保留的内部编号。

<a id="oring"></a>
<a id="fusion"></a>

### 第二步　准备 Oring 的输入

- 没有模型时，先跑 [A3](#exp02)，再按 [B4 说明](#b4) 准备定位器。只有整图权重时，先停在 B4 的缓存检查处。
- 已有完整的原冻结工程时，按下表准备文件。表中给出一种相对路径放法，已有文件可以让变量指向原目录，无须再复制一套。
- 已有 `fusion17/cache/` 中的配套特征时，可跳过提取。已有同次 `results/` 下的 `lock.json` 和完整缓存时，可直接评估，跳过拟合。

原工程的目录约定见 [paths16.py](../src/validation1214/fusion17/paths16.py)。以下是 Linux 示例，需提前放好四个目录。Windows PowerShell 将每行的 `export 名称=路径` 改成 `$env:名称="路径"`。

```bash
export T15ARC=private/fusion/archive
export T16PREV=private/fusion/previous
export T16DATA=private/fusion/manifests
export F17IMAGES=private/fusion/images
```

四个目录依次为原冻结工程（含原工程依赖、冻结权重、features 和 output）、前序实验、原 main-manifests 和 ext-manifests 清单、四个划分的 `*_image.npy`。设置变量不会生成这些文件。

### 第三步　依次提取、拟合和评估

```bash
python src/validation1214/fusion17/region17.py
python src/validation1214/fusion17/fusion17.py
python src/validation1214/fusion17/evaluate17.py
```

| 执行完 | 在 `src/validation1214/fusion17/` 下找 |
|---|---|
| 第一行，提取病灶和软外环特征 | `cache/` 中的 NPZ 和校验 JSON |
| 第二行，拟合并锁定评分与阈值 | `results/` 下各次的 `lock.json`、`train_oof.csv` |
| 第三行，用锁定参数评估 | `汇总表/metrics.csv`、`汇总表/means.csv`、`results/evaluation.json` |

原评价脚本保留早期分组。对照论文最终低占比口径，用第一步核对归档，或按 [完整原统计工程](#archive) 再从逐图记录汇总。要补做表 5-3 另两个外部集，回到 [主实验的外测步骤](#exp02)。

### 第四步　复现三种汇聚对照

这三项共同使用 [表 5-6 的区域提取](#qc)。先确认 `src/compare1218/qc/` 下每次重复的四个划分均保留 `ok.json`、`qc.npz`、`e2.npy`、`q.npy`、`v.npy`。然后分别运行：

```bash
python src/compare1218/heads.py 06
python src/compare1218/heads.py 07
python src/compare1218/heads.py 10
```

依次对应 BAA-LEL、ABMIL、SUA-Net。分开运行是为了让 ABMIL 进入脚本指定的 GPU 路径。每条命令循环处理原来的各次重复。在 `src/compare1218/heads/` 下查看 `best.pt`、各划分 `.npz`、`history.jsonl` 和 `DONE.json`。

若已有完整任务目录，保留 `DONE.json` 可跳过已完成任务。仅有单个 `best.pt` 时，[训练脚本](../src/compare1218/heads.py) 没有单独的只推理开关。


---

<a id="exp07"></a>

## 07　跨主干迁移｜表 5-8

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/06_跨主干迁移/)

在 `run.py` 所在文件夹打开终端。下面的命令逐行执行，上一行成功再继续。

### 第一步　直接复算表 5-8（无需权重）

```bash
python run.py replay --table 5-8
```

**成功标志**　终端显示 `5-8 80 / 80`。打开终端“逐图重算输出”后面的文件夹，看 `data.csv` 的逐次结果。只核对论文结果，完成这一步即可。

[表 5-8 原表](../records/tables/5-8.csv) · [逐项计算过程](../records/计算明细/表5-8_计算明细.csv)

核对第一组 U-Net、BUS-BRA 的 Oring 行，AUROC 应为 **0.7606**，AP 应为 **0.5322**。

### 第二步　从头训练两种主干

先按 [安装说明](setup.md) 准备好 GPU 环境。以下命令每行单独执行：

```bash
python -m pip install -r configs/transfer-requirements.txt
python run.py doctor --device cuda
python run.py check-data
```

**无权重**时，先选下面一组。每条训练命令先跑 `plain`（基线），再跑 `gated`（双分支）。**已有对应的两套模型**时跳过该条，直接到第三步。训练入口要求新的输出目录。

U-Net：

```bash
python tools/stage.py transfer --backbone unet --repeat 1
python tools/stage.py transfer --backbone unet --repeat 2
python tools/stage.py transfer --backbone unet --repeat 3
```

ConvNeur-M1：

```bash
python tools/stage.py transfer --backbone convneur --repeat 1
```

打开 `runs/unet/重复一/` 或 `runs/convneur/重复一/`。`plain/` 和 `gated/` 应分别包含 `best.pth` 和 `inference.json`。这一步只完成两种整图模型。

<a id="transfer"></a>

### 第三步　生成局部评分与跨主干结果

**已有完整原迁移归档时**，检查 `private/archives/` 下是否有 `Mamba论文_两组跨主干迁移实验归档` 和 `Mamba论文_会后补充实验归档_1215`，包含与原清单及定位器匹配的模型、评分参数、参考预测。然后依次执行：

```bash
python src/check_transfer1216/extract.py U-Net 8
python src/check_transfer1216/extract.py ConvNeur-M1 8
python src/check_transfer1216/score.py
python src/check_transfer1216/audit.py
```

打开 `src/check_transfer1216/primary/matched.csv` 查看阈值匹配记录，按 [原统计步骤](#archive) 汇总。

**只有第二步得到的整图权重时**，局部阶段还需要原实验工程。`tools/stage.py` 不会自动把新模型接到区域评分。[U-Net 局部训练](../src/unet/local_experiment.py) 和 [ConvNeur-M1 局部训练](../src/convneur/local_experiment.py) 分别从各自脚本旁的 `plain/`、`gated/` 读取模型，使用原 `src/medmambaMAE/data/` 清单。每次重复都使用独立的原工程工作副本，保留各自的 `plain/`、`gated/`、配套推理配置和源码。U-Net 重复二、三使用各自的差异脚本。**原工作副本中**选一组执行，第一行拟合局部模型，第二行核验 `local/` 的结果；已有完整局部结果只执行第二行。

U-Net（Linux）：

```bash
PYTHONPATH=src/unet/encoder_source:src/unet python src/unet/local_experiment.py
python src/unet/verify_results.py
```

ConvNeur-M1（Linux）：

```bash
PYTHONPATH=src/convneur/encoder_source:src/convneur python src/convneur/local_experiment.py
python src/convneur/verify_results.py
```

没有上述原文件时，第一步仍能复算完整表。


---

<a id="exp08"></a>

## 08　病例可视化｜图 5-1、5-2

[返回实验目录](#contents) · [本实验原始记录](../records/过程记录/07_病例与征象复核/)

在 `run.py` 所在文件夹打开终端。

### 第一步　准备绘图环境

随附的 [病例数组](../records/过程记录/07_病例与征象复核/绘图/case224.npz) 已经保存绘图需要的特征。用它重画两张图不需要显卡和权重。在工程根目录执行：

```bash
python -m pip install numpy matplotlib
```

Windows PowerShell 用下面一行指定中文字体。Linux 请将 `CJK_FONT` 设为机器上已有的中文字体文件路径。

```powershell
$env:CJK_FONT="$env:WINDIR/Fonts/simsun.ttc"
```

### 第二步　把数组复制到输出目录并画图

逐行执行。第一行只复制病例数组，不改原图。

```bash
python -c "from pathlib import Path; import shutil; p=Path('runs/case'); p.mkdir(parents=True,exist_ok=True); shutil.copyfile('records/过程记录/07_病例与征象复核/绘图/case224.npz',p/'case224.npz')"
cd runs/case
python ../../src/case/figures5.py
cd ../..
```

### 第三步　打开结果

在 `runs/case/` 下查看 `fig5a.png` 和 `fig5b.png`，分别与 [论文图 5-1](../records/过程记录/07_病例与征象复核/绘图/fig5a.png) 和 [论文图 5-2](../records/过程记录/07_病例与征象复核/绘图/fig5b.png) 对照。

**如果要重新提取病例特征**，还需要原 A3、定位器、区域参数、对应的测试清单与 QC 缓存。核对病例顺序后，在根目录执行 `python src/case/case5.py`，再运行 `python src/case/figures5.py`。此路线读取刚提取的 `case224.npz`，不用再复制上面的存档数组。


---
<a id="new-results"></a>

## 怎样得到结果表和每个数的计算过程

**从历史逐图预测核对。** 在工程根目录执行下面两行。第二行自动选择刚生成的最新复算目录。请在前一行成功后再执行。

```bash
python run.py replay
python -c "from pathlib import Path; import subprocess,sys; p=max(Path('runs').glob('replay_*')); subprocess.run([sys.executable,'tools/trace_tables.py',str(p)],check=True)"
```

打开 `runs/` 下最新的 `trace_` 文件夹，逐张表查看“论文值、复算值、计算过程”。`replay_` 文件夹里另有 `samples.csv`（样本量）、`data.csv`（逐次指标）、`table-5-3.csv`（主表）。表 5-2 是实验设置，直接看 [表 5-2](../records/tables/5-2.csv)。

**看自己新训练的预测。** `runs/predict/` 下的结果与 `private/inputs/` 历史分数分开。`replay` 默认只用后者。新预测按 `image_id` 和对应测试集的面积占比清单对齐，使用训练集的患者加权中位数筛选。对每次的连续分数计算 AP、AUROC，按各自锁定的阈值计算敏感度、特异度和 F1。表 5-3、5-8 分数据集列出，表 5-4 至 5-7 先在每个数据集内对各次结果取均值，再对 BUS-BRA 和 BUSI 等权平均。单独一份新预测不足以生成全章结果。

<a id="archive"></a>

## 有完整原始预测与清单时重新汇总

只核对归档结果可跳过。此处需要完整原实验工程，输入约定见 [input.py](../src/analysis/input.py) 和 [info.py](../src/analysis/info.py)。以下为 Linux 默认目录示例，最后一个输出目录须尚不存在。

```bash
export CH5_VALIDATION=src/validation1214
export CH5_COMPARE=src/compare1218
export CH5_ARCHIVE=private/archives/Mamba论文_会后补充实验归档_1215
export CH5_TRANSFER=src/check_transfer1216/primary
export CH5_IMAGES=private/逐图复算输入.csv
export CH5_OUTPUT=runs/recomputed
python src/analysis/compute.py
python tools/verify.py --recomputed runs/recomputed
python tools/trace_tables.py runs/recomputed
```

需要的文件依次为各模型冻结结果与阈值、各项对照预测、含 `04_独立复核` 的归档、跨主干 `matched.csv` 及逐图结果、全章原始逐图清单。若要同时导出可迁移输入，在运行 `compute.py` 之前另设 `CH5_TRAIN` 指向训练占比清单，`CH5_EXPORT` 指向未创建的输出目录，再用 `python run.py replay --input` 后接该目录复核。

[返回实验目录](#contents) · [回到首页查看模型、训练和统计源码](../README.md)
