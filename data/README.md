# 数据集与原实验划分

四个数据集按第五章实际纳入的图像整理。清单内使用正斜线，图片和掩膜的路径相对各自清单所在目录。分类标签 0 表示良性，1 表示恶性。使用 `python run.py check-data` 检查图像内容、标注面积、患者划分和逐图预测顺序。

| 数据集 | 训练 | 验证 | 评估 | 评估清单 | 低占比组图像数 |
|---|---:|---:|---:|---|---:|
| BUS-BRA | [1,303](busbra/train.csv) | [191](busbra/val.csv) | 381 | [test.csv](busbra/test.csv) | 203 |
| BUSI | — | — | 645 | [external.csv](busi/external.csv) | 342 |
| BrEaST | — | — | 252 | [external.csv](breast/external.csv) | 152 |
| OASBUD | — | — | 196 | [external.csv](oasbud/external.csv) | 142 |

- **BUS-BRA**　图像保存在 Images，掩膜保存在 Masks。训练、验证、测试患者分别为 744、107、213 人，彼此独立。preprocessing.json 沿用原训练集统计量，清单摘要按相对路径版重新计算。bus_data.csv 为原始元数据。
- **BUSI**　按 benign 和 malignant 保存原图及其掩膜。同一图像有多张掩膜时，清单中以分号分隔路径，按掩膜并集计算占比。
- **BrEaST**　images 与 masks 分别保存纳入评估的原图与肿瘤标注。
- **OASBUD**　images 为实验实际输入的 B 模式图，masks 为原始射频网格上的 ROI。占比使用原始网格计算；显示时如需叠加请先对齐尺寸。source/OASBUD.mat 为原始数据，原实验去除两个重复记录涉及的条目后使用 98 个病灶的 196 个视图，按 external.csv 取样。
- 每个来源的 `auxiliary_masks.csv` 记录图像、掩膜与面积占比。内部训练由 `busbra/train.csv` 驱动，其余三个数据集只做外部测试。分组使用训练集患者等权中位数，测试时只用冻结的分组界值和决策阈值。外部清单保留空患者字段，避免虚构患者身份。

<a id="sources"></a>

## 数据来源及引用

本工程按原实验清单整理数据，挑选了用于良恶性分类的样本，统一了目录及清单格式，计算了面积占比并保存实验划分和预测结果。原始数据的许可独立于仓库代码许可。请按实际使用的数据引用以下来源，保留原始署名。不得尝试重新识别患者。

### BUS-BRA

Wilfrido Gómez-Flores, Maria Julia Gregorio-Calas, Wagner Coelho de Albuquerque Pereira. [BUS-BRA dataset, v1.0](https://doi.org/10.5281/zenodo.8231412). © Programa de Engenharia Biomédica, COPPE, Universidade Federal do Rio de Janeiro. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 本项目保留图像及掩膜，另附患者级划分和预处理参数。

Gómez-Flores W, Gregorio-Calas M J, Pereira W C A. BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems. Medical Physics, 2024, 51, 3110–3123. [DOI 10.1002/mp.16812](https://doi.org/10.1002/mp.16812).

### BUSI

Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863). Data in Brief, 2020, 28, 104863. [作者数据页](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) · [Kaggle 发布页](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)标注 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。本项目选取良性和恶性样本，保留多掩膜并在计算占比时取并集。

### BrEaST

Pawłowska, A., Ćwierz-Pieńkowska, A., Domalik, A., Jaguś, D., Kasprzak, P., Matkowski, R., Fura, Ł., Nowicki, A., & Zolek, N. (2024). A Curated Benchmark Dataset for Ultrasound Based Breast Lesion Analysis (Breast-Lesions-USG) (Version 1) [dataset]. The Cancer Imaging Archive. [https://doi.org/10.7937/9WKK-Q141](https://doi.org/10.7937/9WKK-Q141). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [TCIA 数据页及使用要求](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/)。本项目取其中 252 幅图像及对应标注。

Pawłowska A, Ćwierz-Pieńkowska A, Domalik A, et al. A Curated benchmark dataset for ultrasound based breast lesion analysis. Scientific Data, 2024, 11, 148. [DOI 10.1038/s41597-024-02984-z](https://doi.org/10.1038/s41597-024-02984-z).

### OASBUD

Hanna Piotrzkowska-Wróblewska, Katarzyna Dobruch-Sobczak, Michał Byra, Andrzej Nowicki. Open access database of raw ultrasonic signals acquired from malignant and benign breast lesions. [Zenodo 数据集](https://doi.org/10.5281/zenodo.545928) · [Medical Physics 论文](https://doi.org/10.1002/mp.12538) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，仅限非商业用途。本项目保留原始 MAT 文件，并附实验使用的 B 模式图、ROI 掩膜和筛选后的样本清单。
