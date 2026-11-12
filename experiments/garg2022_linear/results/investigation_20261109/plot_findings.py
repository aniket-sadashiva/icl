import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(sys.argv[1])
checkpoint=json.loads((root/'checkpoint_probe.json').read_text())
context=json.loads((root/'context_probe.json').read_text())
init=json.loads((root/'initialization_d5/results.json').read_text())
official=json.loads((root.parent/'linear_seed0/evaluations/step_500000/iid.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
ax=axes[0,0]
k=[r['context'] for r in official['rows']]
error=[r['estimators']['transformer']['mean'] for r in official['rows']]
ax.plot(k,error,label='Our final 500k model',color='#2357a3',lw=2)
ax.plot(k,[max(1-i/20,0) for i in k],ls='--',label='Optimal expected risk',color='#737373')
ax.scatter([20,40],[.02,.0006],color='#c4463a',label='Paper reported values',zorder=4)
ax.set(xlabel='Context examples',ylabel='Normalized squared error',title='Final reproduction falls short')
ax.legend(fontsize=8)
ax=axes[0,1]
data=context['repeat_query_at_context_index']
ax.plot([int(i)+1 for i in data],list(data.values()),marker='o',color='#c4463a')
ax.axvline(12.5,ls='--',color='#737373')
ax.set(xlabel='Position of the repeated context example (1-based)',ylabel='Normalized squared error',title='Sharp loss of accuracy after example 12',ylim=(0,.36))
ax=axes[1,0]
data=checkpoint['query_gradient']['per_context_label_gradient_rms'][:-1]
ax.bar(range(1,41),data,color=['#2357a3']*12+['#a8bacf']*28)
ax.set(xlabel='Context example position (1-based)',ylabel='RMS prediction gradient w.r.t. label',title='Prediction depends much more on early labels')
ax=axes[1,1]
names={'original':'Original projection init','input_default':'Default input init only','input_output_default':'Default input + output init'}
for name,label in names.items():
    ax.plot([r['step'] for r in init['evaluations']],
            [r['variants'][name]['last_nmse'] for r in init['evaluations']],marker='o',label=label)
ax.set(xlabel='Training updates',ylabel='Held-out normalized query error',title='Controlled initialization diagnostic (d=5)',yscale='log')
ax.legend(fontsize=8)
fig.suptitle('ICL investigation — November 9, 2026',fontsize=16)
fig.savefig(root/'findings.png',dpi=180)
fig.savefig(root/'findings.pdf')
plt.close(fig)

curriculum=json.loads((root/'curriculum_input_default_10k/comparison.json').read_text())
components=json.loads((root/'initialization_components_d5/results.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for name,label in [('original','Original input init'),('input_default','Default input init')]:
    values=curriculum['variants'][name]['all_positions_nmse']
    axes[0].plot(range(len(values)),values,marker='o',ms=3,label=label)
axes[0].plot(range(19),[max(1-k/9,0) for k in range(19)],ls='--',color='gray',label='Optimal expected risk')
axes[0].set(xlabel='Context examples',ylabel='Normalized squared error',title='10,000 updates with the original curriculum\n9 active dimensions; matched data and backbone')
axes[0].legend(fontsize=8)
control=next(r for r in init['evaluations'] if r['step']==2000)['variants']
last=components['evaluations'][-1]['variants']
labels=['Original','Weight scale\nonly','Bias\nonly','Default input\nweights + bias']
values=[control['original']['last_nmse'],last['scale_only']['last_nmse'],last['bias_only']['last_nmse'],control['input_default']['last_nmse']]
axes[1].bar(labels,values,color=['#2357a3','#e78427','#8291a3','#509567'])
for i,v in enumerate(values):axes[1].text(i,v+.02,f'{v:.3f}',ha='center')
axes[1].set(ylabel='Held-out normalized query error',title='Input weight scale is a contributing factor\n2,000 updates; fixed d=5; matched data and backbone',ylim=(0,1.05))
fig.suptitle('ICL initialization validation — diagnostic results, not full replication',fontsize=13)
fig.savefig(root/'initialization_validation.png',dpi=180)
fig.savefig(root/'initialization_validation.pdf')
