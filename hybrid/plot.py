"""Rebuild the overview with public data only."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.lines import Line2D
import numpy as np
from results import read, OUT, BUSES


def draw():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei') if f in fonts),None)
    if not font:
        raise RuntimeError('Install a Chinese font for the report figure.')
    ink,grey = '#163548','#4a6678'
    colors = ['#556e99','#bb4e21','#007c72']
    plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
        'text.color':ink,'axes.labelcolor':grey,'axes.edgecolor':'#bdcfd8',
        'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,'axes.spines.right':False})
    fig,grid = plt.subplots(2,2,figsize=(13,9.1))
    fig.subplots_adjust(left=.082,right=.961,top=.784,bottom=.119,hspace=.55,wspace=.235)
    fig.text(.05,.931,'算力负荷退出推高频率，工频电动机再加速拖慢电压恢复',size=19,weight='bold')
    fig.text(.05,.886,'IEEE 39 节点   /   三站合计 733.51 MW   /   BUS16 深度故障   /   每幅图均以故障清除为零时刻',
             size=11,color=grey)
    legend = ['A   90% UPS + 10% VFD','B   60% UPS + 40% WECC','C   60% UPS + 20% VFD + 20% WECC']
    fig.legend([Line2D([0],[0],color=color,lw=3) for color in colors],legend,
               bbox_to_anchor=(.044,.862),loc='upper left',frameon=False,ncol=3,fontsize=11)
    a,b,c,d = grid.ravel()
    for ax,title in zip(grid.ravel(),['01   80 ms 故障  /  惯量中心频率','02   460 ms 故障  /  三站最低电压',
                                      '03   460 ms 故障  /  站内配套净无功','04   460 ms 故障  /  BUS21 电动机转速']):
        ax.set_title(title,loc='left',pad=12,size=12,weight='bold')
        ax.grid(axis='y',lw=.7,color='#dfe9ee')
        ax.set_axisbelow(True)
        ax.set_xlabel('距故障清除的时间（s）')
    for plan,color in zip('ABC',colors):
        z,_ = read(plan+'80')
        a.plot(z['t']-2.08,z['df']+60,c=color,lw=2)
        z,_ = read(plan+'460')
        t = z['t']-2.46
        b.plot(t,np.min([z[f'V{i}'] for i in BUSES],axis=0),color=color,lw=2)
        q = sum(v for k,v in z.items() if k.startswith('Q'))
        c.plot(t,q,color=color,lw=2)
        if plan!='A':
            d.plot(t,z['WA21'],color=color,lw=2,label=plan+' · 恒转矩')
        if plan=='C':
            d.plot(t,z['WC21'],color=color,lw=1.8,linestyle='--',label='C · 平方转矩，低惯量')
    a.set(xlim=(-.14,3.5),ylim=(59.94,60.54),ylabel='频率（Hz）')
    b.set(xlim=(-.02,.65),ylim=(.22,1.1),ylabel='电压（pu）')
    b.axhline(.9,ls='--',lw=1,c=grey)
    b.text(.012,.925,'0.90 pu',color=grey)
    c.set(xlim=(0,.65),ylabel='净吸收无功（Mvar）')
    c.set_ylim(-50,345)
    d.set(xlim=(-.48,.64),ylim=(-.06,1.25),ylabel='转速 / 同步转速')
    d.legend(loc='upper center',ncol=3,fontsize=8.5,columnspacing=1.1,frameon=False)
    d.axvline(0,c=grey,lw=.9,ls=':')
    fig.text(.05,.031,'460 ms 用于检验失速，属于延长故障的压力测试。图 03 不含原电网背景负荷。图 04 中 A 方案没有直接并网的站内电动机。',color=grey)
    fig.savefig(OUT/'overview.png',dpi=140)
    plt.close(fig)

    fig,axes = plt.subplots(3,1,figsize=(11,8.6),sharex=True)
    fig.subplots_adjust(top=.816,bottom=.117,left=.11,right=.96,hspace=.21)
    fig.text(.055,.93,'提前重连试验  /  BUS20 的 UPS 为什么再次退出？',size=18,weight='bold')
    fig.text(.055,.885,'方案 C   ·   BUS16 故障持续 460 ms   ·   UPS 等待 20 ms，爬坡 200 ms   ·   比较对象仅改变一项设置',color=grey,size=10.5)
    legend = ['混合电动机','电动机改静态负荷','混合电动机，提高过压门槛']
    for i,tag in enumerate(('C460_early','C460_early_static','C460_early_high')):
        z,_ = read(tag)
        t = z['t']
        for ax,y in zip(axes,[z['VF20_2'],z['P20_2'],60+z['df']]):
            ax.plot(t,y,color=[colors[1],colors[0],colors[2]][i],lw=2.0,
                    ls=['-','--',':'][i],label=legend[i])
    axes[0].axhline(1.1,ls='--',lw=.9,c=ink)
    axes[0].set_ylim(.95,1.145)
    axes[0].set_xlim(2.94,5.3)
    axes[0].text(4.35,1.109,'原过压门槛 1.10 pu',size=9,color=grey)
    axes[0].legend(frameon=False,loc='lower left',ncol=3,bbox_to_anchor=(-.01,1.02))
    for ax,yl in zip(axes,['滤波电压（pu）','UPS 取电（MW）','惯量中心频率（Hz）']):
        ax.set_ylabel(yl)
        ax.grid(axis='y',lw=.7,color='#dfe9ee')
        ax.axvspan(3.138,3.638,color='#d18b49',alpha=.11)
        ax.axvline(3.638,lw=.9,ls=':',color=grey)
    axes[1].text(3.72,51,'147.06 MW 支路退出',color=colors[1],size=10)
    axes[-1].set_xlabel('仿真时间（s）')
    fig.text(.055,.028,'阴影为原门槛下的 0.5 s 过压计时。提前重连和提高过压门槛均为机理试验，不作为现场保护整定建议。',color=grey)
    fig.savefig(OUT/'retrip.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    draw()
