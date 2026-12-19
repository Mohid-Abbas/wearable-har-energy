"""Regenerate the paper's vector figures from the supplied experiment outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
dest = root/'figures'
dest.mkdir(exist_ok=True)
means = pd.read_csv(root/'data/means.csv')
folds = pd.read_csv(root/'data/folds.csv')
recall = pd.read_csv(root/'data/class_recall.csv')
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.axisbelow':True})
colors=['#274d77','#bd6a36','#147b71']
methods=['Rank scan','Separate FFT','Shared FFT']
datasets=['mhealth','wharf']
fig,axes=plt.subplots(1,2,figsize=(6.9,2.7),layout='constrained')
for ds,ax in zip(datasets,axes):
    f=means[means.dataset==ds]
    for j,method in enumerate(methods):
        g=f[f.method==method]
        ax.plot(g.budget,100*g.macro_f1,color=colors[j],ls=['-','--',':'][j],
                marker=['o','s','D'][j],ms=6-j,label=method)
    ax.axhline(100*f.loc[f.method=='Full','macro_f1'].item(),color='.4',ls='-.',label='Full set')
    ax.set(title=ds.upper(),xlabel='Budget (µJ per window)',xticks=[500,1500,3000],ylabel='Mean macro-F1 (%)')
    ax.grid(axis='y',alpha=.24)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.savefig(dest/'budget.pdf')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(6.9,3.65),layout='constrained')
for ds,ax in zip(datasets,axes):
    g=recall.query("dataset==@ds and method=='Shared FFT' and budget==500").sort_values('recall')
    y=np.arange(len(g))
    ax.barh(y,100*g.recall,color=colors[2],height=.64)
    ax.plot(100*g.recall,y,'o',color=colors[0],ms=2)
    ax.set_yticks(y,[v.replace('_',' ') for v in g.activity],fontsize=7.5)
    ax.set(title=ds.upper(),xlim=(-1,103),xlabel='Pooled recall (%)',xticks=[0,25,50,75,100])
    ax.grid(axis='x',alpha=.2)
fig.savefig(dest/'activities.pdf')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout='constrained',sharey=True)
for ds,ax in zip(datasets,axes):
    g=folds.query('dataset==@ds and budget==3000').pivot(index='fold',columns='method',values='macro_f1')
    for i,m in enumerate(['Rank scan','Separate FFT']):
        ax.scatter(np.arange(5)+1+(i-.5)*.16,100*(g['Shared FFT']-g[m]),marker=['o','D'][i],color=colors[i],label=m,s=26)
    ax.axhline(0,color='.4',lw=.8)
    ax.set(title=ds.upper(),xticks=range(1,6),xlabel='Held-out fold')
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Shared FFT minus baseline\n(macro-F1 points)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
fig.savefig(dest/'paired.pdf')
