from input import *
A=Path(os.getenv('CH5_ARCHIVE','private/archives/Mamba论文_会后补充实验归档_1215'))
P=Path(os.getenv('CH5_TRANSFER','src/check_transfer1216/primary'))
L=rd(next((A/'04_独立复核').glob('24*csv')))
# 旧分组记录只用于查找原预测路径。评价掩膜由原始 occupancy 和 q2 生成。
L=L[(L.批次=='backbone') & (L.组别=='low')]
M=rd(P/'matched.csv')
S=rd(V/'extern24/comparison/seeds.csv')
D=rd(Path(os.getenv('CH5_IMAGES','private/逐图复算输入.csv')))
names={'BRA':'BUS-BRA','BUSI':'BUSI','Br':'BrEaST','OASBUD':'OASBUD'}
