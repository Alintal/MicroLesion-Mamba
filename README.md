# 微小稀疏病灶分类与 Mamba 优化

本仓库提供第五章实验源码、四个数据集的实验划分与影像、逐图预测、训练记录、表格计算明细和病例绘图文件。未附训练权重。各数据集保留原许可，见[数据来源及引用](data/README.md#sources)。

## 下载完整工程

安装 Git 和 [Git LFS](https://git-lfs.com/) 后，依次运行以下命令。已有旧版克隆的用户可在工程内执行 `git pull --ff-only` 和 `git lfs pull`。

```bash
git lfs install
git clone https://github.com/Alintal/MicroLesion-Mamba.git
cd MicroLesion-Mamba
git lfs pull
```

大文件 `data/oasbud/source/OASBUD.mat` 由 Git LFS 保存。若下载后仅有几行文字，请在工程内运行 `git lfs pull`。用 Python 3.11 或 3.12 运行 `python run.py check` 可直接核对归档汇总值。下面的 `replay` 则从逐图记录重新计算。

**先选实验，点第一列。** 每页的第一步用随附记录复算论文结果，不需要显卡和权重。想自己训练或用已有模型推理，接着看同一页的第二步。第一次建议直接看 [02 主实验](docs/experiments.md#exp02)。

## 先打开终端

- **Windows**　在文件夹里找到 `run.py`，点击资源管理器的地址栏，输入 `powershell`，回车。
- **Linux 服务器**　在 `run.py` 所在文件夹打开终端。若命令只有 `python3` 可用，以下命令里的 `python` 换成 `python3`。

先执行 `python --version`，建议 Python 3.11 或 3.12。复制下面的一行，看到 `Total: 248` 表示全章 248 个核对项都与论文一致。

```bash
python run.py replay
```

## 选择要复现的实验

| 点这里看步骤 | 论文位置 | 要做的事 |
|---|---|---|
| [01　数据检查与分组](docs/experiments.md#exp01) | 表 5-1、5-2 | 检查四个数据集与训练配置 |
| [02　主实验](docs/experiments.md#exp02) | 表 5-3 | R、A3、B4、Oring 在四个数据集上的结果 |
| [03　编码方法对照](docs/experiments.md#exp03) | 表 5-4 | A3 与 CBAM、CoordAtt、串行适配、AFF |
| [04　接入阶段与结构消融](docs/experiments.md#exp04) | 表 5-5 | 逐一运行 11 种结构或单跑一个配置 |
| [05　征象对照与提取耗时](docs/experiments.md#exp05) | 表 5-6a、5-6b | 十四项、九项、Guo、Magnuska |
| [06　软外环与汇聚对照](docs/experiments.md#exp06) | 表 5-7 | B4、SUA-Net、ABMIL、BAA-LEL、Oring |
| [07　跨主干迁移](docs/experiments.md#exp07) | 表 5-8 | U-Net 与 ConvNeur-M1 |
| [08　病例可视化](docs/experiments.md#exp08) | 图 5-1、5-2 | 用现有数组重新生成两张图 |

**自己训练前**　先按 [安装说明](docs/setup.md) 检查显卡和依赖。随附四个数据集和历史预测，未包含模型权重。整图分类可以从头启动。局部评分和部分对照还需要原工程缓存，各页已列出所需文件。

[查看论文结果和日志](records/README.md) · [查目录用途](docs/directories.md) · [完整复现手册](docs/experiments.md)

## 按第五章查源码

[统一启动与续训](run.py) · [分阶段训练入口](tools/stage.py) · [逐步复现命令](docs/experiments.md) · [全部目录用途](docs/directories.md)

按表号找到实验，横向查看各阶段实际调用的文件。同一个文件承担多个步骤时，链接旁标出相应函数。表 5-3 的 R、A3、B4、Oring 分开列出，方便沿着模型的构建顺序查代码。

| 实验 | 核心模型或方法 | 训练或拟合 | 推理或特征提取 | 结果统计与核验 |
|---|---|---|---|---|
| 表 5-1、5-2 数据划分与训练设置 | [患者采样与预处理](src/validation1214/src/datasets.py) · [分组界值](tools/cutoff.py) | [准备数据](src/medmambaMAE/prepare_data.py) · [生成配置](tools/make_configs.py) | [清单与掩膜检查](tools/check_data.py) | [样本计数](tools/portable.py) · [训练参数](src/validation1214/src/protocol.json) |
| 表 5-3　R、A3 整图分类 | [ResNet-18 分类器](src/validation1214/src/models/classifier.py) · [双分支](src/validation1214/src/models/mamba_block.py) · [状态空间扫描](src/validation1214/src/models/selective_ssm.py) | [训练入口](src/validation1214/src/train.py) · [单轮训练](src/validation1214/src/engine.py) | [验证集定阈值](src/validation1214/src/evaluate.py) · [逐图预测](src/validation1214/src/predict.py) | [分类指标](src/validation1214/src/utils/metrics.py) · [主表统计](src/analysis/compute.py) |
| 表 5-3　B4 定位与十四项评分 | [定位器与征象定义](src/morph/models/local_morphology.py) · [分类器接入](src/morph/models/classifier.py) | [解码器与评分器拟合](src/morph/scripts/train_local_morphology.py) `fit` | [留出集预测](src/morph/scripts/train_local_morphology.py) `heldout` · [整图与局部分支](src/morph/predict.py) | [区域评分评估](src/validation1214/fusion17/evaluate17.py) · [主表统计](src/analysis/compute.py) |
| 表 5-3　Oring 病灶与软外环 | [区域特征](src/validation1214/fusion17/region17.py) · [融合模型](src/validation1214/fusion17/fusion17.py) | [深度评分拟合](src/validation1214/fusion17/fusion17.py) `train` | [冻结模型前向](src/validation1214/fusion17/teacher16.py) · [融合预测](src/validation1214/fusion17/fusion17.py) `predict_all` | [BUS-BRA 与 BUSI](src/validation1214/fusion17/evaluate17.py) · [四数据集汇总](src/analysis/compute.py) |
| 表 5-3　BrEaST、OASBUD 外部测试 | [BrEaST 冻结模型](src/validation1214/validate18/run18.py) · [OASBUD 冻结模型](src/validation1214/extern24/run24.py) | 沿用上面各阶段的冻结参数 | [BrEaST 推理](src/validation1214/validate18/run18.py) · [OASBUD 推理](src/validation1214/extern24/run24.py) | [BrEaST 评估](src/validation1214/validate18/evaluate18.py) · [外部集评估](src/validation1214/extern24/evaluate24.py) |
| 表 5-4　编码对照 | [CBAM](src/compare1218/adapt/models/cbam.py) · [Coordinate Attention](src/compare1218/adapt/models/coord.py) · [A1 串行分支](src/compare1218/adapt/models/mamba_block.py) · [AFF](src/compare1218/adapt/models/aff.py) | [对照任务](src/compare1218/jobs2.py) · [训练](src/compare1218/adapt/train.py) | [结构接入](src/compare1218/adapt/models/classifier.py) · [统一推理](src/compare1218/encoder.py) | [逐图计算](src/analysis/compute.py) · [平均 AP、AUROC](tools/verify.py) |
| 表 5-5　接入阶段与消融 | [各配置定义](src/validation1214/src/pilot.py) · [门控与分支](src/validation1214/src/models/mamba_block.py) · [卷积对照](src/validation1214/src/models/conv_control.py) | [生成消融配置](tools/make_configs.py) · [训练](src/validation1214/src/train.py) | [逐图预测](src/validation1214/src/predict.py) | [对齐与统计](src/analysis/compute.py) · [跨数据集平均](tools/verify.py) |
| 表 5-6a　十四项与 Bianconi 九项 | [十四项定义](src/validation1214/regional/local_morphology.py) · [九项定义](src/compare1218/traditional.py) | [同条件拟合](src/compare1218/fittrad.py) | [共享预测区域](src/compare1218/extract.py) · [特征提取](src/compare1218/traditional.py) | [区域核验](src/compare1218/audit.py) · [首测计时](tools/bench56.py) · [AP 增量](tools/verify.py) |
| 表 5-6b　Guo、Magnuska 对照 | [Guo 瘤内及瘤周特征](src/compare1218/guo05.py) · [Magnuska 轮廓及外接框](src/compare1218/traditional.py) | [特征拟合](src/compare1218/fittrad.py) | [特征提取](src/compare1218/traditional.py) · [分类预测](src/compare1218/fittrad.py) | [计时](tools/bench56.py) · [耗时倍数与平均指标](tools/verify.py) |
| 表 5-7　深度汇聚对照 | [BAA-LEL 分区](src/compare1218/zonal.py) · [ABMIL 门控](src/compare1218/heads.py) · [SUA-Net 汇聚](src/compare1218/pool10.py) · [本文软外环](src/validation1214/fusion17/region17.py) | [对照头拟合](src/compare1218/heads.py) `work` · [本文评分](src/validation1214/fusion17/fusion17.py) | [共享特征](src/compare1218/extract.py) · [汇聚预测](src/compare1218/heads.py) `predict` | [逐图统计](src/analysis/compute.py) · [两数据集平均](tools/verify.py) |
| 表 5-8　U-Net | **[编码器与分类头](src/unet/encoder_source/network.py)** · [双分支](src/unet/encoder_source/models/mamba_block.py) · [定位器](src/unet/encoder_source/models/local_morphology.py) | [整图训练](src/unet/encoder_source/train.py) · [局部训练](src/unet/local_experiment.py) | [验证与定阈值](src/unet/encoder_source/evaluate.py) · [局部推理](src/unet/local_experiment.py) · [区域特征](src/check_transfer1216/extract.py) | [结果核验](src/unet/verify_results.py) · [深度评分](src/check_transfer1216/score.py) · [阈值匹配](src/check_transfer1216/audit.py) |
| 表 5-8　ConvNeur-M1 | **[主干定义](src/convneur/model/convneur.py)** · [分类器接入](src/convneur/encoder_source/network.py) · [双分支](src/convneur/encoder_source/models/mamba_block.py) · [定位器](src/convneur/encoder_source/models/local_morphology.py) | [整图训练](src/convneur/encoder_source/train.py) · [局部训练](src/convneur/local_experiment.py) | [验证与定阈值](src/convneur/encoder_source/evaluate.py) · [局部推理](src/convneur/local_experiment.py) · [区域特征](src/check_transfer1216/extract.py) | [结果核验](src/convneur/verify_results.py) · [深度评分](src/check_transfer1216/score.py) · [阈值匹配](src/check_transfer1216/audit.py) |
| 图 5-1、5-2　病例与征象复核 | [门控特征](src/validation1214/src/models/mamba_block.py) · [局部征象](src/validation1214/regional/local_morphology.py) | 复用已训练模型 | [病例前向](src/case/case5.py) · [分量提取](src/case/fill5.py) | [绘图](src/case/figures5.py) · [评分参数提取](src/case/q50verify.py) · [BI-RADS 相关性](src/case/q50review.py) |

**从预测到论文表格**　[原始记录对齐](src/analysis/compute.py) → [导出逐图分数](src/analysis/export_scores.py) → [按低占比组重算指标](tools/portable.py) → [求均值并核对论文值](tools/verify.py) → [生成逐项计算明细](tools/trace_tables.py)。

迁移实验的两份整图训练脚本都从各自的 `encoder_source/network.py` 导入 `EncoderClassifier`。看 U-Net 如何接入 Mamba，直接打开 [network.py](src/unet/encoder_source/network.py)，查看 `gated` 配置下的 E4、E5。

[返回实验目录](docs/experiments.md#contents)

请按[各数据集的许可](data/README.md#sources)使用和引用数据。病例编号仅用于匹配实验记录，请勿尝试识别个人。
