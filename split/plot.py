"""Recreate the Chinese summary plot from the published cases."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
import pandas as pd
import numpy as np
from analyze import read, OUT, BUSES


def plot():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei') if f in fonts),None)
    if not cn:
        raise RuntimeError('Install a Chinese font to render the summary plot.')
    ink,slate,blue,red,green = '#163548','#637a8a','#155fa7','#bd4820','#007b6b'
    plt.rcParams.update({'font.family':[cn,'DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
        'text.color':ink,'axes.labelcolor':slate,'axes.edgecolor':'#bdcfd8',
        'xtick.color':slate,'ytick.color':slate,'axes.spines.top':False,'axes.spines.right':False})
    fig,grid = plt.subplots(2,2,figsize=(13,8.8))
    fig.subplots_adjust(left=.085,right=.963,top=.817,bottom=.113,hspace=.62,wspace=.245)
    fig.text(.05,.927,'三站集中退出推高频率，快速恢复取电带来第二次电压跌落',size=19,weight='bold')
    fig.text(.05,.88,'IEEE 39 节点   /   三站共 733.51 MW   /   90% UPS + 10% 冷却 VFD   /   BUS16 并联故障，仿真第 2 秒开始',
             size=11,color=slate)
    a,b,c,d = grid.ravel()
    for ax,title in zip(grid.ravel(),['A   退出规模随故障时长阶梯式增加','B   80 ms 故障下的惯量中心频率',
                                     'C   三站恢复取电的时间分布','D   恢复阶段的三站最低电压']):
        ax.set_title(title,loc='left',pad=13,size=13,weight='bold')
        ax.grid(axis='y',lw=.7,color='#dfe9ee')
        ax.set_axisbelow(True)
    table = pd.read_csv(OUT/'grid.csv').set_index('case')
    row = table.loc[['width20','width40','width60','central30','width100','width120']]
    xx = np.arange(6)
    events = pd.read_csv(OUT/'events.csv')
    vfd = events[(events.load=='VFD')&events.cease_s.notna()].groupby('case').rated_MW.sum()
    vfd = vfd.reindex(row.index,fill_value=0.)
    a.bar(xx,row.off_MW-vfd,color=blue,width=.59,label='UPS')
    a.bar(xx,vfd,bottom=row.off_MW-vfd,color='#e39a48',width=.59,label='冷却 VFD')
    for k,y in enumerate(row.off_MW):
        a.text(k,y+18,f'{y:.1f}',ha='center',size=9)
    a.set(ylim=(0,865),xlabel='故障持续时间（ms）',ylabel='退出分支的故障前有功（MW）')
    a.set_xticks(xx,row.duration_ms)
    a.legend(frameon=False,loc='upper left')
    for name,color,label in [('central30',blue,'90/10 原参数'),('area_stay',slate,'关闭欠压退出')]:
        x,_=read(name)
        b.plot(x['t'],x['coi_Hz'],color=color,lw=2,label=label)
        r=table.loc[name]
        b.text(r.freq_peak_s+.18,r.freq_peak_Hz+.017,f'{r.freq_peak_Hz:.3f} Hz',color=color,weight='bold')
    b.set(xlim=(1.5,7),ylim=(59.90,60.57),xlabel='仿真时间（s）',ylabel='频率（Hz）')
    b.legend(frameon=False,loc='upper right')
    for name,label,color,style in [('area_fast','0.5 s 爬坡',red,'-'),
                                    ('area_stagger','10 s 错峰',green,'--'),
                                    ('central30','10 s 原参数',blue,'-')]:
        x,_ = read(name)
        c.plot(x['t'],x['total'],style,color=color,lw=1.95,label=label)
        low = np.min([x[f'V{bus}'] for bus in BUSES],axis=0)
        d.plot(x['t'],low,style,color=color,lw=1.8,label=label)
    c.set(xlim=(7,27),ylim=(0,840),xlabel='仿真时间（s）',ylabel='三站合计有功（MW）')
    d.set(xlim=(8.5,21),ylim=(.86,1.06),xlabel='仿真时间（s）',ylabel='端电压（pu）')
    for ax in (c,d):
        ax.legend(frameon=False,loc='upper center',ncol=3,fontsize=9,columnspacing=1.3)
    d.text(11.1,.874,f"{table.loc['area_fast','min_V_since_ramp']:.3f} pu",color=red,weight='bold')
    fig.text(.05,.029,'B–D 为同一故障。错峰组按 BUS4、20、21 分别等待 5、8、11 秒。冷却 VFD 跳闸后在 32 秒仿真内保持离线。',color=slate)
    fig.savefig(OUT/'response.png',dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    plot()
