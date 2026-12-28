"""Publication plot. Inputs are synthetic cases only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from results import TABLE,PAIR
from identify import trace
from transfer import channels


def figure():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False, 'font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#c3cfd7','text.color':'#183349',
                         'axes.labelcolor':'#355366','xtick.color':'#355366','ytick.color':'#355366'})
    fig,grid=plt.subplots(2,2,figsize=(12.6,8.5))
    fig.subplots_adjust(left=.086,right=.965,top=.84,bottom=.10,wspace=.24,hspace=.53)
    fig.text(.047,.938,'IEEE 39 节点  /  三站算力负荷与机组相对摆动',size=19,weight='bold')
    fig.text(.047,.895,'BUS 4、20、21 合计 733.51 MW   ·   60 Hz 系统   ·   观测量为 38 号与 34 号机组转速差（折算频率）',
             size=11,color='#4a677a')
    ax,bx,cx,dx=grid.ravel()
    colors=['#5376a7','#007a76','#d88529']
    sweep=pd.read_csv(TABLE/'tones.csv')
    fr=pd.read_csv(TABLE/'response.csv')
    for bus,c in zip((4,20,21),colors):
        sub=fr[fr.bus==bus]
        direct=sweep[(sweep.bus==bus)&(sweep.dt==.002)&(sweep.command_per_site_MW==5)]
        ax.plot(sub.hz,sub.gain_mHz_MW,c=c,lw=2,label=f'BUS{bus}')
        ax.scatter(direct.hz,direct.gain_mHz_MW,c=c,edgecolors='white',s=40,zorder=4)
        if bus==20:
            bx.plot(sub.hz,sub.phase_deg,c=c,lw=2)
            bx.scatter(direct.hz,direct.phase_deg,c=c,edgecolors='white',s=40,zorder=4)
    for a in (ax,bx):
        a.axvline(1.02,color='#788f9c',ls='--',lw=1,zorder=0)
        a.set(xlim=(.6,1.6),xlabel='激励频率 (Hz)')
    ax.set(ylim=(0,2.6),ylabel='转速差增益 (mHz/MW)')
    ax.legend(frameon=False,fontsize=9,loc='upper right')
    bx.set(ylabel='相对实际注入功率的相位 (°)')
    bx.text(.05,.16,'曲线为脉冲估计，圆点为独立正弦试验',transform=bx.transAxes,fontsize=9)
    t,d,meta=trace('s1020')
    y=channels(d,PAIR)[:,0]
    cx.plot(t-22,y,color=colors[1],lw=1.5)
    cx.axvline(0,color='#657e8b',ls='--')
    cx.set(xlim=(-5,12),xlabel='相对停激时刻 (s)',ylabel='转速差 (mHz)')
    cx.text(.48,.88,'停激后自由衰减',transform=cx.transAxes,fontsize=10)
    burst=pd.read_csv(TABLE/'burst.csv')
    x=np.arange(4)
    for i,step in enumerate([2.,1.,.5,.25]):
        z=burst.loc[burst.step_ms==step].sort_values('scale')['zeta_median_pct'].reset_index(drop=True)
        dx.plot([i-.12,i+.12],z,color='#a1b5be',lw=2)
        for j,label in enumerate(['无新增负荷','加三站并调整调度']):
            dx.scatter(i+(-.12 if j==0 else .12),z.iloc[j],color=colors[j],s=50,
                       zorder=3,label=label if i==0 else None)
            dx.annotate(f'{z.iloc[j]:.2f}',(i+(-.12 if j==0 else .12),z.iloc[j]),
                        textcoords='offset points',xytext=(-15,5) if j==0 else (12,-10),
                        ha='center',fontsize=9)
    dx.set(xlim=(-.55,3.55),xticks=x,xticklabels=['2','1','0.5','0.25'],xlabel='积分步长 (ms)',ylabel='辨识阻尼比中位数 (%)')
    dx.margins(y=.50)
    dx.legend(frameon=False,loc='upper left',fontsize=9,ncol=2)
    for a,title in zip(grid.ravel(),['A    三站分别注入时的响应','B    BUS20 激励下的相位变化',
                                     'C    BUS20 持续 1.02 Hz、5 MW 正弦停激','D    相同十周期激励停激后的阻尼估计']):
        a.set_title(title,loc='left',weight='bold',pad=11,fontsize=12)
        a.grid(axis='y',color='#e3eaee',lw=.8)
        a.set_axisbelow(True)
    fig.savefig(TABLE/'response.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    figure()
