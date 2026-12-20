# 安装与数据准备

[返回首页](../README.md) · [实验步骤](experiments.md)

## 装好环境

核对论文汇总值时，直接执行 `python run.py check` 即可。自行训练时，请按下文准备数据。训练建议在新的 Python 3.11 或 3.12 环境中执行。已有适配的环境先运行 `python run.py doctor`。仅安装 CUDA 工具包还需要能使用显卡的 PyTorch。

Windows 可在解压后的 `chapter5` 文件夹地址栏输入 `cmd`，回车。首次创建环境用下面两行。

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

Linux 用下面两行。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

英伟达显卡环境示例，驱动需支持对应运行时。该安装方案沿用原实验的 PyTorch 版本。如已装好兼容的 torch 和 torchvision，可直接检查环境。

```bash
nvidia-smi
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python run.py doctor --device cuda
```

看到显卡型号和 CUDA tensor check 成功后，可试 `python run.py smoke`。它在临时目录生成 20 张合成图，用 A3 做两轮流程测试，中途换目录，再续训和推理。合成结果不进入论文。RTX 4060 的显存和原实验服务器不同，先用默认单模型运行，遇到显存不足请停止其他显存占用任务。

## 选择一种数据准备方式

**已有论文划分。** 放入原训练集、验证集、测试集及训练集归一化配置。保留患者划分和与 `train.csv` 对应的 `preprocessing.json`。不要用另一次随机划分代替。

```text
data/busbra/
  train.csv
  val.csv
  test.csv
  preprocessing.json
  images/
```

清单为 UTF-8 CSV。`image_path` 相对各自清单所在目录解析。良性为 0，恶性为 1。训练和验证需要患者编号，测试允许不提供标签，仍需保留 `patient_id` 表头。下面仅演示字段。

```csv
image_id,image_path,patient_id,label
I001,images/image001.png,P001,0
I002,images/image002.png,P002,1
```

**自己的数据。** 为了保留论文的划分，请另建 `datasets/new/`，将本段的 `data/busbra/` 替换成新目录，启动参数加 `--data datasets/new`。 参照 [metadata.example.csv](../data/busbra/metadata.example.csv) 填写 `data/busbra/metadata.csv`。每行一幅原图，同一患者的图像共用编号，原图与掩膜分开。两类都需要足够患者，才能分层划分。执行 `python run.py`，第一次将按患者生成 70% 训练、10% 验证、20% 测试的清单和训练集统计量，保存在 `data/busbra/splits/`。再次运行复用这组文件。迁移时保持清单与图片的相对位置不变。若已提供 `train.csv` 则直接使用现有清单。

**只做推理。** 提供测试清单及原图即可。`python run.py --test data/busi/external.csv` 可以指定其他清单。若没有 `inference.json`，只提供最佳模型还需原验证清单和图像重新确定阈值。

## 迁移模型

| 当前任务 | 运行目录要带走的文件 | 同一条命令的行为 |
|---|---|---|
| 推理 | best.pth 和配套 inference.json | 校验哈希和模型结构后直接推理 |
| 续训 | 完整运行目录，至少 best.pth、last.pth，尚未生成 inference.json | 恢复模型、优化器、缩放器、采样与轮次 |
| 重定阈值 | 仅 best.pth，另提供原验证集和测试集 | 复核验证图像与原预测后生成 inference.json |
| 新训练 | 新的空运行目录 | 依照训练协议启动 |

只使用可信检查点。续训时保持同一代码版本、同一训练配置、相同清单文件和原图，保留目录层级。跨系统复制时不要改变清单换行符。程序校验源码和数据内容；遇到不匹配会终止。历史实现的断点若与本版代码不相容，请用成套的最佳模型和推理配置做预测，或使用原实现续训。

```bash
python run.py --plan
python run.py --data datasets/busbra --work experiments-A/main --model A3 --repeat 1 --device cuda
```

`--work` 指向各模型文件夹的父目录，例如 `experiments-A/main/A3_重复一/` 的父目录。不同训练任务使用不同的父工程目录，不要将另一轮实验的文件混入同一目录。训练集校验后开始迭代，日志在每轮末更新。首次试跑可加 `--stop-after 1`，去掉它再次运行即可按原训练预算继续。

## 常见问题

- `ModuleNotFoundError`　确认当前终端激活了安装依赖的环境。使用 `python -m pip`，避免 pip 与 Python 指向不同环境。
- 找不到图片时先核对清单路径。保留原清单的项目应移动整个数据目录，不能只复制 CSV。旧设备的绝对路径不会自动变成新设备上的图片。
- 表格独立复算只需要`private/inputs/` 目录。缺少该目录时可先执行 `python run.py check`，它读取逐次汇总记录。
- 不要把 `data/`、`private/`、`runs/`、权重、病例图或外部缓存提交到公开仓库。
