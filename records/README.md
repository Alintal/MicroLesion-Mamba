# 第五章实验结果与计算明细

在仓库根目录执行 `python run.py check`，核对全部 248 项。只看主结果时执行 `python run.py check --table 5-3`。

| 论文结果 | 计算依据 |
|---|---|
| [表 5-1](tables/5-1.csv) | [计算明细](计算明细/表5-1_计算明细.csv) |
| [表 5-2](tables/5-2.csv) | [训练协议](../src/validation1214/src/protocol.json) |
| [表 5-3](tables/5-3.csv) | [计算明细](计算明细/表5-3_计算明细.csv) |
| [表 5-4](tables/5-4.csv) | [计算明细](计算明细/表5-4_计算明细.csv) |
| [表 5-5](tables/5-5.csv) | [计算明细](计算明细/表5-5_计算明细.csv) |
| [表 5-6a](tables/5-6a.csv) | [计算明细](计算明细/表5-6a_计算明细.csv) |
| [表 5-6b](tables/5-6b.csv) | [计算明细](计算明细/表5-6b_计算明细.csv) |
| [表 5-7](tables/5-7.csv) | [计算明细](计算明细/表5-7_计算明细.csv) |
| [表 5-8](tables/5-8.csv) | [计算明细](计算明细/表5-8_计算明细.csv) |

[逐次指标](data.csv) · [样本数](samples.csv) · [计时记录](timing.csv) · [训练日志](epochs.csv) · [实验环境](environments.csv)

[核对程序](../tools/verify.py) 定义各表的模型映射、平均和舍入方法。运行 `python tools/trace_tables.py` 可从汇总记录生成计算明细。训练与推理步骤见 [实验手册](../docs/experiments.md)。
