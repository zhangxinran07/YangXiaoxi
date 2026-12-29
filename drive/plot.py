"""Draw the paired experiments from the public archive."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from audit import OUT, read, BUSES

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#bdc8d4','text.color':'#17334c',
                     'xtick.color':'#40566a','ytick.color':'#40566a','axes.labelcolor':'#40566a'})
navy,teal,rust,gray = '#1b4872','#00877c','#c54820','#798897'
fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(12,7.8))
fig.subplots_adjust(left=.075,right=.967,bottom=.09,top=.828,hspace=.51,wspace=.21)
fig.text(.075,.935,'冷却变频器的转速恢复如何改变取电功率',fontsize=18,weight='bold')
fig.text(.075,.888,'IEEE 39 节点  /  方案 C  /  清除故障记为 0 ms  /  左列为 BUS20 中度暂降，右列为 BUS16 延长故障',color='#53677c',fontsize=11)


def data(tag):
    x,_ = read(tag)
    t = x['t']
    return (t-t[1:][np.diff(t)==0][-1])*1000,x


for ax,title,ylabel,right in [
    (a,'A   BUS20 单站冷却支路','有功功率  /  MW',400),
    (b,'B   三站冷却支路持续在线，改变转矩控制','合计有功  /  MW',800),
    (c,'C   BUS20 直流电压与轴转速','标幺值',400),
    (d,'D   保护延时对三站最低电压的影响','电压  /  pu',800)]:
    ax.set_title(title,loc='left',fontsize=12,pad=12,color=navy,weight='bold')
    ax.set(xlim=(-300 if right==400 else -100,right),ylabel=ylabel,xlabel='距清除故障的时间  /  ms')
    ax.grid(axis='y',alpha=.25)
    ax.axvspan(-300,0,color='#e7edf3',zorder=-2)
    ax.axvline(0,color=gray,lw=.8)
for tag,label,color,style in [('M0','PERC1',gray,'--'),('M1','平方转矩',teal,'-'),('Mconst','恒转矩',rust,':')]:
    t,x = data(tag)
    a.plot(t,x['P20_4'],label=label,color=color,ls=style,lw=2)
t,x = data('M1')
c.plot(t,np.sqrt(x['ED20_4']),label='直流电压',color=navy,lw=2)
c.plot(t,x['WD20_4'],label='轴转速',color=teal,lw=2)
for tag,label,color,style in [('Lopen','无转速反馈',gray,'--'),('Lthrough','平方转矩',teal,'-'),('Lfixed','恒转矩',rust,':')]:
    t,x = data(tag)
    b.plot(t,sum(x[f'P{k}_4'] for k in BUSES),label=label,color=color,ls=style,lw=2)
for tag,label,color,style in [('L1','延时 20 ms',navy,'--'),('Lthrough','延时 1 s',rust,'-')]:
    t,x = data(tag)
    d.plot(t,np.min([x[f'V{k}'] for k in BUSES],axis=0),label=label,color=color,ls=style,lw=1.9)
d.axhline(.9,color=gray,ls=':',lw=1)
d.text(25,.936,'0.90 pu',color=gray)
d.text(432,.53,'恢复到 0.90 pu\n332 → 344 ms',fontsize=11,color=navy)
a.set_ylim(34,68)
b.set_ylim(20,220)
c.set_ylim(.85,1.06)
d.set_ylim(.2,1.24)
for ax in (a,b,c,d):
    ax.legend(loc='upper left',ncol=3,frameon=False,fontsize=9,columnspacing=1.15)
fig.savefig(OUT/'response.png',dpi=150)
