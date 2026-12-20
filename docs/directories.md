# 代码目录与用途

相同名称的 models 和 utils 隶属于各自的工程版本。请使用对应的上级入口，避免混用。

| 目录 | 功能 |
|---|---|
| [configs](../configs/) | 整图、迁移和工具的环境及训练配置。 |
| [configs/convneur](../configs/convneur/) | 表 5-8 的 convneur 主干训练参数。 |
| [configs/convneur/重复一](../configs/convneur/重复一/) | 表 5-8 的 convneur 主干重复一训练参数。 |
| [configs/unet](../configs/unet/) | 表 5-8 的 unet 主干训练参数。 |
| [configs/unet/重复一](../configs/unet/重复一/) | 表 5-8 的 unet 主干重复一训练参数。 |
| [configs/unet/重复三](../configs/unet/重复三/) | 表 5-8 的 unet 主干重复三训练参数。 |
| [configs/unet/重复二](../configs/unet/重复二/) | 表 5-8 的 unet 主干重复二训练参数。 |
| [docs](../docs/) | 执行步骤、路径约定、第三方来源与目录地图。 |
| [records](../records/) | 图像级指标的汇总结果、逐轮日志和环境记录。 |
| [records/tables](../records/tables/) | 当前第五章的表格 CSV 快照，用于逐格对照。 |
| [src](../src/) | 论文实验源代码，按历史工程保留模块导入关系。 |
| [src/analysis](../src/analysis/) | 表 5-1、5-3 至 5-8 的逐图预测读取、配对和指标计算。 |
| [src/case](../src/case/) | 图 5-1、5-2 的病例提取、绘图、十四项复算与医师分级分析。 |
| [src/check_transfer1216](../src/check_transfer1216/) | 表 5-8 的特征提取、深度评分、阈值匹配和核验。 |
| [src/compare1218](../src/compare1218/) | 十项前人工作适配，服务表 5-4、5-6、5-7。 |
| [src/compare1218/adapt](../src/compare1218/adapt/) | 表 5-4 替换编码模块使用的训练代码。 |
| [src/compare1218/adapt/models](../src/compare1218/adapt/models/) | 上一级工程所用网络定义与模块。 |
| [src/compare1218/adapt/utils](../src/compare1218/adapt/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/compare1218/orig](../src/compare1218/orig/) | 原 A3 加载和特征提取依赖，保持与既有模型接口一致。 |
| [src/compare1218/orig/models](../src/compare1218/orig/models/) | 上一级工程所用网络定义与模块。 |
| [src/compare1218/orig/utils](../src/compare1218/orig/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/convneur](../src/convneur/) | 表 5-8 的 ConvNeur-M1 主干与定位、读出、验证。 |
| [src/convneur/encoder_source](../src/convneur/encoder_source/) | 该主干的整图数据、训练及分类器。 |
| [src/convneur/encoder_source/models](../src/convneur/encoder_source/models/) | 上一级工程所用网络定义与模块。 |
| [src/convneur/encoder_source/utils](../src/convneur/encoder_source/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/convneur/model](../src/convneur/model/) | ConvNeur-M1 混合卷积架构。 |
| [src/convneur/model/titans_pytorch](../src/convneur/model/titans_pytorch/) | ConvNeur-M1 的记忆模块和扫描算子。 |
| [src/medmambaMAE](../src/medmambaMAE/) | 表 5-1 的内部数据划分、外部清单与训练集预处理。 |
| [src/medmambaMAE/utils](../src/medmambaMAE/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/morph](../src/morph/) | 原 B4 的定位器和真实形态、回声征象训练。 |
| [src/morph/models](../src/morph/models/) | 上一级工程所用网络定义与模块。 |
| [src/morph/scripts](../src/morph/scripts/) | 定位、证据与征象训练入口。 |
| [src/morph/utils](../src/morph/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/unet](../src/unet/) | 表 5-8 的 U-Net 编码器、局部训练和验证。 |
| [src/unet/encoder_source](../src/unet/encoder_source/) | 该主干的整图数据、训练及分类器。 |
| [src/unet/encoder_source/models](../src/unet/encoder_source/models/) | 上一级工程所用网络定义与模块。 |
| [src/unet/encoder_source/utils](../src/unet/encoder_source/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/unet/reference_source](../src/unet/reference_source/) | 局部训练需要的读出与定位代码。 |
| [src/unet/重复三](../src/unet/重复三/) | 重复三 对应的局部训练与验证差异文件。 |
| [src/unet/重复二](../src/unet/重复二/) | 重复二 对应的局部训练与验证差异文件。 |
| [src/validation1214](../src/validation1214/) | 整图训练及冻结后区域评分、外部验证。 |
| [src/validation1214/aux16](../src/validation1214/aux16/) | 恢复编码端接口、缓存约定、扫描核查和迁移所需操作。 |
| [src/validation1214/extern24](../src/validation1214/extern24/) | 冻结方案跨数据集验证，提供主表阈值与原预测。 |
| [src/validation1214/fusion17](../src/validation1214/fusion17/) | 定位与门控后特征、区域评分拟合和融合。 |
| [src/validation1214/regional](../src/validation1214/regional/) | 冻结后评估、定位解码器、征象测量及读出对照。 |
| [src/validation1214/sameregion25](../src/validation1214/sameregion25/) | 同一定位区域下的特征提取、深度拟合与重放对照。 |
| [src/validation1214/src](../src/validation1214/src/) | 表 5-3 和表 5-5 的 ResNet-18 训练、消融、预测。 |
| [src/validation1214/src/models](../src/validation1214/src/models/) | 上一级工程所用网络定义与模块。 |
| [src/validation1214/src/utils](../src/validation1214/src/utils/) | 上一级训练工程的配置、指标、检查点和文件工具。 |
| [src/validation1214/validate18](../src/validation1214/validate18/) | BrEaST 独立外部推理与验证。 |
| [tools](../tools/) | 界值计算、训练配置生成、CPU 计时和表格核验。 |
