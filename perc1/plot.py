"""Compare measured simulated outputs with and without the station model."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from evaluate import BASE,read


def plot():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    cn=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei') if f in fonts),None)
    if not cn:
        raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC to regenerate this plot.')
    plt.rcParams.update({'font.family':[cn,'DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
        'text.color':'#173347','axes.labelcolor':'#425e70','axes.edgecolor':'#bbcdd6',
        'xtick.color':'#425e70','ytick.color':'#425e70','axes.spines.top':False,'axes.spines.right':False})
    fig,grid=plt.subplots(2,2,figsize=(13,8.6))
    fig.subplots_adjust(left=.085,right=.965,bottom=.11,top=.823,hspace=.58,wspace=.23)
    fig.text(.052,.932,'三站改用 PERC1 后，主要差异出现在低电压期间和恢复阶段',fontsize=19,weight='bold')
    fig.text(.052,.884,'IEEE 39 节点  /  三站合计 733.51 MW  /  BUS20 施加扰动  /  相对转速为 38 与 34 号机组之差',color='#476476',size=11)
    a,b,c,d=grid.ravel()
    for ax,title in zip(grid.ravel(),['A    1.02 Hz 附近仍有明显放大','B    停激后阻尼差小于步长影响',
            'C    80 ms 暂降触发取电中止','D    同一故障下的机组相对转速']):
        ax.set_title(title,loc='left',pad=12,weight='bold',size=13)
        ax.grid(axis='y',color='#e2eaed',linewidth=.8)
        ax.set_axisbelow(True)
    tones=pd.read_csv(BASE/'tones.csv')
    m=pd.read_csv(BASE/'modes.csv').set_index('case')
    for i,(pr,label,color) in enumerate([('pq','原指定功率','#547198'),('ups','PERC1 · UPS','#bc501f')]):
        sub=tones[tones.profile==pr]
        x=np.arange(4)+(i-.5)*.34
        a.bar(x,sub.gain_mHz_MW,.31,color=color,label=label)
        a.set_xticks(range(4),[f'{v:g}' for v in sub.hz])
        s=m.loc[[f'{pr}_burst{step}' for step in (2000,1000,500)]]
        x=np.arange(3)+(i-.5)*.15
        y=s.damping_pct
        b.errorbar(x,y,yerr=[y-s.low_pct,s.high_pct-y],fmt='o',color=color,capsize=5,lw=1.7)
        for k,r in zip(x,y):
            b.text(k+(.04 if i else -.04),r,f'{r:.2f}',va='center',ha='left' if i else 'right',color=color)
        t,data,_=read(pr+'_sag3500')
        c.plot(t,100*data['P20'],c=color,lw=2)
        d.plot(t,data['delta'],c=color,lw=1.6)
    a.legend(frameon=False,loc='upper right',ncol=2)
    a.set(xlabel='指令频率（Hz）',ylabel='转速差幅值 / 站端功率幅值（mHz/MW）',ylim=(0,2.72))
    b.set(xlabel='积分步长（ms）',ylabel='阻尼比（%）',xlim=(-.47,2.47),ylim=(7.6,9.1))
    b.set_xticks(range(3),['2','1','0.5'])
    b.text(.035,.90,'点为中位数，竖线为 18 种拟合的范围',transform=b.transAxes,color='#466674',size=9)
    c.set(xlabel='仿真时间（s）',ylabel='BUS20 站端有功（MW）',xlim=(1,20),ylim=(-20,282))
    c.set_xticks([2,5,7,10,13,15,17,20])
    c.text(4.6,25,'暂停取电',ha='center',color='#a0441b')
    c.text(11.6,157,'约 10 s 恢复',color='#a0441b',ha='center')
    d.set(xlabel='仿真时间（s）',ylabel='相对转速（mHz）',xlim=(1.8,9))
    for ax in (c,d):
        ax.axvspan(2,2.08,color='#935d2d',alpha=.14)
    fig.text(.052,.023,'C、D 采用相同的并联故障导纳。参数取自 NERC LMWG 讨论稿的 UPS 场景，未按具体站点校准。',size=10,color='#476476')
    fig.savefig(BASE/'comparison.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    plot()
