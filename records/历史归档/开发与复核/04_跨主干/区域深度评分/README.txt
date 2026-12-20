区域深度评分跨主干补充复核
先打开 00_跨主干完整模型补充实验.html。单独发送该 HTML 可查看主体结果，不需要上传患者级原始资料。个人研究归档包含原始记录标识，勿整包外发。

主分析使用原工程实现，额外核查只改变区域深度评分的有效视野定义。没有修改原论文、原迁移结果或服务器文件。
原训练 U-Net 重复一、重复二、重复三 与 ConvNeur-M1 17。每组均直接复用本次对应的原主干、定位器和旧有局部评分。双分支和原编码器是分别训练的。没有为本次分析重选检查点或重训主干。原验证集选阈值，原测试集与外部数据仅作评价。复算后补做的验证集检出数对齐为事后阈值分析，不能替换约登指数主分析。

1. 目录
primary 为原工程覆盖率汇聚，binary 为论文式（4-21）二值有效视野的平行复核。
features 与 features_binary 为相应的四个划分特征缓存。x 前半为病灶特征，另存 ring_mean，差值在双精度下重算。JSON 记录原检查点及图像、文件清单和特征摘要。旧工程基准特征只用于检查，binary 与旧工程的病灶响应存在差异是更换视野定义的结果。
两套结果的 metrics.csv 含逐次输出，metrics_avg.csv 含算术均值和样本标准差，paired.csv 含配对 AUROC 差及 95% 百分位区间。matched.csv 和 matched_avg.csv 是单独的阈值诊断。每套主干每次运行另存训练后的系数、标准化参数、阈值、验证和测试逐例预测、模型及输入文件指纹。
BRA_patient 内部患者级，BUSI_image 外部图像级。BRA_low/mid/high 和 BUSI_low/mid/high 均为图像级，仅用于分层。分界按原 lock.json 的完整数字比较。分层不参与拟合与阈值选择。
plain 原编码器。A3 对应双分支整图。B4、CNN 为双分支整图分别融合十四项及 CNN。Oring、CNN+r 分别给前述两种配置加 0.5r。逐例文件 B4_logit 与 CNN_logit 已包括整图分数。逐例概率与汇总用未四舍五入的原值。sen、spe、F1、ACC 在英文文件中以 0 至 1 比例表示，中文汇总为百分数。Brier 为均方概率误差，NB20 为阈值 0.20 时 (TP-0.25FP)/n。
配对重抽 2000 次，固定随机数 12152026。内部按真值类别分层抽患者，外部不分层抽图像。三次训练用同一批患者或图像，取同一重抽中各次差值的均值。仅反映固定模型下的抽样不确定性。主表为各次指标均值，不能由均值反推混淆矩阵。
2. 复算
建议在此目录的副本中运行，输出会写回同名文件。CPU 部分可直接读取 features 和 features_binary。复核环境 Python 3.12.16、numpy 2.2.6、scipy 1.18.1、scikit-learn 1.7.2。默认 BASE_ARCHIVE=archive/学习资料/数据存档，从本次目录的上层读取原有迁移归档，另由 Mamba论文_会后补充实验归档_1215/01_实验原件/1214_正式补充实验/P0-P5_冻结主干与病灶感知汇聚 读取原始划分、标签与占比分层信息。迁移数据指纹和锁定阈值将自动核对。
python score.py
python audit.py
python score.py --binary
python audit.py --binary
python report.py

3. 从既有权重重新提取特征（可选，CPU 复算不需要）
原工作区 archive/Documents/Codex/2026-11-17/workspace/work；设置环境变量 BASE_WORK 为该路径，PYTHONPATH 指向其 validation1214/cuda_runtime16/lib。使用该 work 下 ch4-pilot/venv/Scripts/python.exe，PyTorch 2.6.0+cu124，GTX 1660 Ti。使用 validation1214/aux16 的模型接口、图像缓存及旧特征对照，validation1214/transfer_deps16 和 D 盘原工程。代码只在不存在同名特征缓存时执行提取；如需从头验证请在新的空目录中仅复制脚本并设置上述路径。scan16 仅供冻结参数，不能用作全参数训练。依赖快照用于保存本次调用的关键实现，原权重不重复存储。
python extract.py U-Net 12
python extract.py ConvNeur-M1 8
python extract_binary.py U-Net 12
python extract_binary.py ConvNeur-M1 8

4. 核对
protocol.txt 记载主分析初始做法。与旧归档同源的特征、整图 logits 比对见 features 中的 JSON 与日志。逐次评价由 score.py 自动检查 32 行旧指标、阈值和混淆矩阵。软汇聚有效视野更正建议见 HTML 第四部分。二值分支仅将式（4-21）的汇聚输入改为二值指示图，原十四项和 CNN 预测始终不变。
