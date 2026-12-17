"""Rebuild PDF figures from checked-in aggregate metrics. Run from any folder."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
results = here.parents[2] / 'results'
base = json.loads((results/'general_nli/metrics.json').read_bytes())['overall']
folder = results/'generalization/attempt-005'
final = json.loads((folder/'project.json').read_bytes())['overall']
external = json.loads((folder/'external.json').read_bytes())
mpl.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'font.size':10,
                     'text.color':'#202D3A','axes.labelcolor':'#202D3A',
                     'xtick.color':'#202D3A','ytick.color':'#596774'})
blue,teal,muted,line,ink,gold = '#2B5783','#167C80','#788898','#BDCEDD','#202D3A','#BE8529'
def save(fig,name):
    fig.savefig(here/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

fig=plt.figure(figsize=(2.76,1.48))
ax=fig.add_axes([0,.01,1,.98])
ax.set(xlim=(0,530),ylim=(-.4,2.6))
ax.axis('off')
nei=base['confusion_matrix']['NOT ENOUGH INFO']
miss=nei['REFUTES']+nei['SUPPORTS']
counts=[base['invalid'],miss,base['n']-base['correct']-base['invalid']-miss]
for i,(name,value,color) in enumerate(zip(['No valid label','NEI judged as support or refutation','Other wrong labels'],counts,[muted,blue,gold])):
    y=2-i
    ax.barh(y-.14,value,height=.26,color=color)
    ax.text(0,y+.17,name,fontsize=9,va='bottom')
    ax.text(518,y-.14,str(value),fontweight='bold',ha='right',va='center')
save(fig,'errors')

fig=plt.figure(figsize=(5.68,1.97))
ax=fig.add_axes([.081,.17,.919,.66])
x=np.arange(3)
labels=['SUPPORTS','REFUTES','NOT ENOUGH INFO']
for i,(method,col) in enumerate([(base,muted),(final,teal)]):
    h=[method['classes'][lab]['recall']*100 for lab in labels]
    bars=ax.bar(x+(i-.5)*.37,h,.34,color=col,label=['Baseline','BFGV-v3'][i])
    ax.bar_label(bars,fmt='%.2f',padding=2,fontsize=9.1)
ax.set(ylim=(0,119),xlim=(-.56,2.56))
ax.set_xticks(x,['Supports','Refutes','Not enough info'])
ax.set_yticks([0,50,100],['0%','50%','100%'])
ax.set_axisbelow(True)
ax.hlines([0,50],-.56,2.56,color=line,lw=.55,zorder=0)
for sp in ax.spines.values():sp.set_visible(False)
ax.tick_params(length=0,pad=5,labelsize=9.3)
fig.text(.0,.92,'Recall by true label (%)',color=blue,weight='bold',size=10)
fig.legend(loc='upper right',bbox_to_anchor=(1.0,1.035),ncol=2,frameon=False,fontsize=9.2,handlelength=1.35)
save(fig,'recall')

# Paired 2,000-draw group bootstrap, seed 42. See diagnostics/audit_attempt005.py.
ci=[(-.01162842,.05965861),(-.00134851,.018585),(-.00237965,.0340146)]
a=external['transfer']
d=[a['macro_delta'][k] for k in ['anli','proofwriter']]+[a['mean_delta']]
fig=plt.figure(figsize=(5.68,1.56))
ax=fig.add_axes([.415,.19,.56,.64])
ax.set(xlim=(-.02,.065),ylim=(-.5,2.5))
ax.axvline(0,color=ink,linewidth=.9,ls='--')
ax.set_xticks([-.02,0,.02,.04,.06],['−0.02','0','+0.02','+0.04','+0.06'])
ax.set_yticks([])
for sp in ax.spines.values():sp.set_visible(False)
ax.tick_params(length=0,pad=4,labelsize=8.8)
for i,lab in enumerate(['ANLI R2 (333)','ProofWriter (330)','Equal-weight mean']):
    lo,hi=ci[i]
    y=2-i
    col=teal if i==2 else blue
    ax.errorbar(d[i],y,xerr=[[d[i]-lo],[hi-d[i]]],fmt='o',markersize=5.4,capsize=3,lw=1.5,color=col)
    w='bold' if i==2 else 'normal'
    fig.text(0,.19+.64*(y+.5)/3,lab,va='center',size=9.25,weight=w)
    fig.text(.376,.19+.64*(y+.5)/3,f'{d[i]:+.4f}',va='center',ha='right',size=9.25,weight=w,color=col)
for xx,lab in [(0,'Source (items)'),(.282,'Gain'),(.415,'Change in macro F1 with 95% intervals')]:
    fig.text(xx,.898,lab,size=9.5,color=blue,weight='bold')
save(fig,'transfer')

# Row-normalized confusion matrices. An invalid prediction counts as a miss.
from matplotlib.patches import Rectangle
fig = plt.figure(figsize=(5.68,1.77))
for left, method, name in [(.104,base,'Baseline'),(.611,final,'BFGV-v3')]:
    ax=fig.add_axes([left,.20,.386,.63])
    counts=np.array([[method['confusion_matrix'][g][p] for p in labels+['INVALID']] for g in labels])
    assert counts.sum(axis=1).tolist()==[1398,1386,1623]
    assert counts.trace()==method['correct'] and counts[:,-1].sum()==method['invalid']
    rates=counts*100/counts.sum(axis=1)[:,None]
    ax.pcolormesh(rates, cmap='Blues',vmin=0,vmax=100,edgecolors='white',linewidth=1.1)
    ax.set(xlim=(0,4),ylim=(3,0))
    ax.set_xticks(np.arange(4)+.5,['S','R','NEI','Invalid'])
    ax.set_yticks(np.arange(3)+.5,['S','R','NEI'])
    ax.tick_params(length=0,pad=4,labelsize=9,colors=ink)
    ax.set_title(name,weight='bold',color=blue,fontsize=10.4,pad=5)
    for row,col in np.ndindex(rates.shape):
        v=rates[row,col]
        ax.text(col+.5,row+.5,f'{v:.2f}' if v else '0',ha='center',va='center',
                color='white' if v>50 else ink,fontsize=8.9,weight='bold' if row==col else 'normal')
    ax.add_patch(Rectangle((1.02,2.02),.96,.96,fill=False,ec=gold,lw=1.55))
    for spine in ax.spines.values():spine.set_visible(False)
fig.text(.5,.01,'S = Supports          R = Refutes          NEI = Not enough info          Values in %',ha='center',size=8.3,color=ink)
save(fig,'confusion')
