"""Plot measured channels from the 50 Hz paired cases."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from metrics import read, BUSES, OUT

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#bdc8d4','text.color':'#183350',
                     'xtick.color':'#40566a','ytick.color':'#40566a','axes.labelcolor':'#40566a'})
navy,teal,rust,gray = '#1b4872','#00877c','#c54820','#758596'
fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(12.6,8.2),sharex='col')
fig.subplots_adjust(left=.082,right=.967,bottom=.088,top=.815,hspace=.38,wspace=.245)
fig.text(.082,.935,'50 Hz 下的工频电机与电压恢复',fontsize=18,weight='bold')
fig.text(.082,.88,'BUS16 三相故障  /  左列持续 460 ms，右列持续 530 ms  /  横轴零点为清除故障，灰底为故障期间',color='#53677c',fontsize=11)


def channels(tag):
    x,_=read(tag)
    t=x['t']
    return (t-t[1:][np.diff(t)==0][-1])*1000,x


for name,label,col,ls in [('wecc','WECC',navy,'-'),('six','独立三组',gray,':'),('five','五成分',rust,'--')]:
    t,x=channels('L_'+name)
    a.plot(t,x['WA21'],ls,lw=2,color=col,label=label)
for key,label,col,ls in [('WB21','WECC B',navy,'-'),('WC21','WECC C',teal,'-'),('WB21','合并 B+C',rust,'--')]:
    t,x=channels('L_five' if col==rust else 'L_wecc')
    c.plot(t,x[key],ls,lw=2,color=col,label=label)
for name,label,col,ls in [('trip_wecc','WECC',navy,'-'),('unprotected_wecc','WECC 关保护',teal,':'),
                          ('trip_five','五成分',rust,'--')]:
    t,x=channels(name)
    b.plot(t,sum(x[f'Qconv{k}'] for k in BUSES),ls,lw=2,color=col,label=label)
    d.plot(t,np.min([x[f'V{k}'] for k in BUSES],axis=0),ls,lw=2,color=col,label=label)
for ax,title,yl in [(a,'A   BUS21 恒转矩电机','转速  /  pu'),(b,'B   三站工频电机和静负荷净无功','无功  /  Mvar'),
                    (c,'C   BUS21 平方转矩电机','转速  /  pu'),(d,'D   三站最低电压','电压  /  pu')]:
    ax.set_title(title,loc='left',color=navy,fontsize=12,weight='bold',pad=10)
    ax.set_ylabel(yl)
    ax.grid(axis='y',alpha=.26)
    left,right=(-500,600) if ax in (a,c) else (-65,480)
    ax.set_xlim(left,right)
    ax.axvspan(-460 if ax in (a,c) else left,0,color='#edf1f6',zorder=-1)
    ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=9,columnspacing=1.2)
    vals = np.concatenate([y.get_ydata()[(y.get_xdata()>=left)&(y.get_xdata()<=right)] for y in ax.lines])
    lo,hi = vals.min(),vals.max()
    ax.set_ylim(lo-.08*(hi-lo),hi+.27*(hi-lo))
a.axhline(0,color=gray,lw=.85,ls=':')
d.axhline(.9,color=gray,lw=.85,ls=':')
for ax in c,d:
    ax.set_xlabel('距清除故障的时间  /  ms')
fig.savefig(OUT/'response.png',dpi=125)
