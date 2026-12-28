"""Draw the replay check directly from the generated numbers."""
from pathlib import Path
import numpy as np

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    d=Path(__file__).resolve().parent
    read=lambda name: np.genfromtxt(d/(name+'.csv'),names=True,delimiter=',')
    q=read('replay_rates')
    p=read('replay_pressure')
    z=read('replay_nodes')
    model=read('2001_nodes')
    navy,green,orange,muted='#122e46','#00796f','#bc5326','#47627a'
    plt.rcParams.update({'font.size':10,'text.color':navy,'axes.labelcolor':navy,
                         'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.edgecolor':'#adc1ce','axes.titleweight':'bold',
                         'axes.titlecolor':navy,'legend.frameon':False,'legend.fontsize':9})
    fig=plt.figure(figsize=(12,7.9),facecolor='white')
    fig.text(.065,.943,'Replaying the Imperial well test',size=21,weight='bold')
    fig.text(.065,.898,'SPE 77688 pressure markers   /   SPE 102575 measured rates   /   21 derivative nodes   /   dimensionless units',color=muted,size=11)
    a=fig.add_axes([.075,.55,.89,.25])
    a.set_title('Pressure at 273 reconstructed sample times',loc='left',pad=12)
    a.scatter(p['time_inferred'],p['p_input'],color='white',edgecolor=muted,s=18,linewidth=.9,label='Digitized measurement',zorder=3)
    a.scatter(p['time_inferred'],p['p_replay'],color=green,s=9,label='Replay',zorder=4)
    for v in q[q['q_measured']==0]:
        a.axvspan(v['start'],v['end'],color='#eaf0f4',zorder=0)
    a.set_xlim(-1500,201500)
    a.set_ylim(0,66)
    a.set_xticks(np.arange(0,200001,25000))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v,j:f'{int(v):,}'))
    a.set(xlabel='Elapsed time',ylabel='Pressure')
    a.legend(loc='lower right',ncol=2,facecolor='white',frameon=True,edgecolor='white')
    a.text(.005,.053,'Shading marks shut-ins',transform=a.transAxes,color=muted,fontsize=9)
    b=fig.add_axes([.075,.15,.412,.25])
    b.set_title('Derivative recovered from the noisy data',loc='left',pad=12)
    b.loglog(z['time'],model['fig1_model'],color=orange,linestyle='--',lw=1.5,label='Model, SPE 71574')
    b.loglog(z['time'],z['d_replay'],color=green,lw=2,label='Replay')
    b.scatter(z['time'],z['d_2002_vector'],s=33,facecolor='none',edgecolor=navy,linewidth=.9,label='Published estimate',zorder=4)
    b.set(xlabel='Elapsed time',ylabel='Unit-rate derivative',xlim=(1,3.5e5),ylim=(.012,6))
    b.set_xticks([1,10,100,1000,10000,100000])
    b.xaxis.set_major_formatter(FuncFormatter(lambda v,j:f'{int(v):,}'))
    b.legend(loc='lower right',fontsize=8.7)
    c=fig.add_axes([.565,.15,.40,.25])
    c.set_title('Rate differences in the eight flow periods',loc='left',pad=12)
    flow=q[q['q_measured']>0]
    v=flow['replay_minus_onur']*1e6
    c.axhline(0,color=navy,linewidth=.8)
    c.bar(np.arange(1,9),v,width=.58,color=green)
    c.set(xlabel='Flow period in chronological order',ylabel='(Replay − Onur) × 10⁶',ylim=(-28,24))
    c.set_xticks(np.arange(1,9))
    for ax in (a,b,c):
        ax.grid(axis='y',alpha=.34,color='#b6c7d2')
        ax.set_axisbelow(True)
    fig.text(.065,.034,'The published estimate and replay agree closely. Both depart from the model at early and late times.',size=11,color=navy)
    fig.savefig(d/'replay.png',dpi=135)
    plt.close(fig)

if __name__=='__main__':
    plot()
