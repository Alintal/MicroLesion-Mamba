# coding: utf-8
import numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
import os
font=FontProperties(fname=os.environ.get('CJK_FONT'),size=10)
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.linewidth':.5,'axes.unicode_minus':False})
a=np.load('case224.npz')
def fig1():
 f=plt.figure(figsize=(5.32,2.27))
 for i,(ky,x,tx) in enumerate([('g2',.035,'（a）第二阶段'),('g3',.437,'（b）第三阶段')]):
  ax=f.add_axes([x,.155,.341,.80])
  im=ax.imshow(a[ky],cmap='magma',vmin=.30,vmax=1,interpolation='none')
  ax.contour(a['truth'],levels=[.5],colors=['#ffffff'],linewidths=1,extent=(-.5,len(a[ky])-.5,len(a[ky])-.5,-.5),origin='lower')
  ax.set(xlim=(-.5,len(a[ky])-.5),ylim=(len(a[ky])-.5,-.5),xticks=[],yticks=[])
  f.text(x+.171,.036,tx,fontproperties=font,ha='center')
 cb=f.colorbar(im,cax=f.add_axes([.833,.155,.030,.80]),ticks=[.3,.5,.7,.9,1])
 cb.ax.tick_params(length=2,pad=3)
 f.savefig('fig5a.png',dpi=340);plt.close(f)
def fig2():
 f=plt.figure(figsize=(5.43,2.04))
 for ky,x,txt in [('q',.008,'（a）定位概率'),('pred',.345,'（b）预测区域'),('truth',.682,'（c）人工标注')]:
  ax=f.add_axes([x,.164,.304,.809])
  im=ax.imshow(a[ky],cmap='gray',interpolation='nearest',vmin=0,vmax=1)
  ax.set(xticks=[],yticks=[])
  f.text(x+.152,.038,txt,fontproperties=font,ha='center')
 f.savefig('fig5b.png',dpi=340);plt.close(f)
fig1();fig2()
