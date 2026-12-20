"""Make a standalone report from the locked seed17 result files."""
import csv
import html
import json
from pathlib import Path

job = Path(__file__).resolve().parent
data = job/'local'
read = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
r = read(data/'results.json')
threshold = read(data/'locked_thresholds.json')
cross = read(data/'cross_architecture.json')['comparisons']
labels = {'plain':'U-Net 编码器','U-A':'编码器＋双分支 Mamba','U-B':'整图＋14项测量与逻辑回归','U-C':'整图＋同掩膜 CNN'}
def grid(header, rows):
    def tr(values,cell):
        return '<tr>'+''.join(f'<{cell}>{html.escape(str(x))}</{cell}>' for x in values)+'</tr>'
    return '<table>'+tr(header,'th')+''.join(tr(row,'td') for row in rows)+'</table>'
def score_table(split):
    rows=[]
    for tag,title in labels.items():
        s=r[split][tag]
        rows.append([title, f"{threshold[tag]:.4f}", f"{s['auroc']:.4f}", f"{s['ap']:.4f}"]+
                    [f"{100*s[k]:.2f}" for k in ('sensitivity','specificity','f1','accuracy')]+
                    [s[k] for k in ('tp','fp','tn','fn')])
    return grid(['评分方式','内部验证阈值','AUROC','AP','敏感度/%','特异度/%','F1/%','准确率/%','TP','FP','TN','FN'],rows)
def interval(entry):
    return f"{entry['difference']:+.4f} [{entry['ci95'][0]:+.4f}, {entry['ci95'][1]:+.4f}]"
rows=[]
for name,s in r['occupancy']['groups'].items():
    rows.append([{'all':'全部','low':'低','middle':'中','high':'较高'}[name],s['images'],f"{s['mean_dice']:.4f}"]+
                [f"{s['image_auroc'][k]:.4f}" for k in labels])
parts=[
    '<meta charset="utf-8"><title>U-Net 跨主干实验</title><style>body{max-width:1060px;margin:40px auto;font:16px/1.65 system-ui;color:#182838}table{border-collapse:collapse;margin:15px 0 32px}td,th{border:1px solid #9aa8af;padding:6px 10px;text-align:right}td:first-child{text-align:left}th{background:#edf2f3}</style>',
    '<h1>U-Net 编码器跨主干对照实验</h1><p>种子 17。主干采用五级双卷积编码器，通道宽度为 48、96、192、384、768。普通编码器和加入两处 Mamba 的编码器各自从头训练 150 轮，按 BUS-BRA 验证患者 AUROC 选取检查点。定位器使用冻结门控编码器 E4 的细网格空间输入和 E5 的粗网格空间输入、扫描输出，以深层上下文组合四个逐通道卷积核，再融合双尺度特征及同图灰度，解码至 64×64，采用人工掩膜监督训练 24 轮。两种局部评分共享预测区域，沿用预设系数 0.5。CNN 使用验证患者融合 AUROC 选择轮次。BUSI 复用内部验证阈值。</p>',
    '<h2>BUS-BRA 内部测试，213 名患者</h2>',score_table('test'),
    '<h2>BUSI 外部测试，645 幅图像</h2>',score_table('external'),
    '<h2>同一测试队列上的组间差值</h2>',
    grid(['配对比较','患者 AUROC 差值 [95% 区间]'],[(labels[k.split(" minus ")[0]]+" 减 "+labels[k.split(" minus ")[1]],interval(v)) for k,v in r['test']['paired_patient_auroc'].items()]),
    '<h2>与原论文 seed17 的整体架构比较</h2><p>按相同的 381 幅内部测试影像对齐，再聚合至 213 名患者。三个参照依次为原 A3、B4、原同掩膜 CNN。两个架构各自产生定位区域，跨架构差值反映整套配置变化。</p>',
    grid(['评分方式','原架构 AUROC','U-Net AUROC','U-Net 减原架构 [95% 区间]','原架构 AP','U-Net AP'],
         [[labels[k],f"{v['archive_auroc']:.4f}",f"{v['unet_auroc']:.4f}",interval(v['paired_unet_minus_archive']),f"{v['archive_ap']:.4f}",f"{v['unet_ap']:.4f}"] for k,v in cross.items()]),
    '<h2>BUS-BRA 按原图病灶面积占比分层</h2><p>分层界值取训练集按患者加权的第 25、50 百分位。Dice 使用测试标注评价已生成的预测区域。</p>',
    grid(['组别','图像数','平均 Dice','普通编码器 AUROC','双分支整图 AUROC','14项融合 AUROC','CNN 融合 AUROC'],rows)]
(job/'report.html').write_text(''.join(parts),encoding='utf-8')
