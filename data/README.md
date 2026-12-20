# 数据集与原实验划分

下表列出第五章的实验划分。请先按 [安装说明](../docs/setup.md) 准备获授权的数据，以下清单路径相对 `data/`。仓库仅提供 [元数据样例](busbra/metadata.example.csv)。清单内使用正斜线，图片和掩膜的路径相对各自清单所在目录。分类标签 0 表示良性，1 表示恶性。补齐数据和逐图记录后使用 `python run.py check-data` 检查图像内容、标注面积、患者划分和逐图预测顺序。

| 数据集 | 训练 | 验证 | 评估 | 评估清单 | 低占比组图像数 |
|---|---:|---:|---:|---|---:|
| BUS-BRA | 1,303 (`busbra/train.csv`) | 191 (`busbra/val.csv`) | 381 | test.csv (`busbra/test.csv`) | 203 |
| BUSI | — | — | 645 | external.csv (`busi/external.csv`) | 342 |
| BrEaST | — | — | 252 | external.csv (`breast/external.csv`) | 152 |
| OASBUD | — | — | 196 | external.csv (`oasbud/external.csv`) | 142 |

- **BUS-BRA**　图像保存在 Images，掩膜保存在 Masks。训练、验证、测试患者分别为 744、107、213 人，彼此独立。preprocessing.json 沿用原训练集统计量，清单摘要按相对路径版重新计算。bus_data.csv 为原始元数据。
- **BUSI**　按 benign 和 malignant 保存原图及其掩膜。同一图像有多张掩膜时，清单中以分号分隔路径，按掩膜并集计算占比。
- **BrEaST**　images 与 masks 分别保存纳入评估的原图与肿瘤标注。
- **OASBUD**　images 为实验实际输入的 B 模式图，masks 为原始射频网格上的 ROI。占比使用原始网格计算；显示时如需叠加请先对齐尺寸。source/OASBUD.mat 为原始数据，原实验去除两个重复记录涉及的条目后使用 98 个病灶的 196 个视图，按 external.csv 取样。
- 每个来源的 `auxiliary_masks.csv` 记录图像、掩膜与面积占比。内部训练由 `busbra/train.csv` 驱动，其余三个数据集只做外部测试。分组使用训练集患者等权中位数，测试时只用冻结的分组界值和决策阈值。外部清单保留空患者字段，避免虚构患者身份。
