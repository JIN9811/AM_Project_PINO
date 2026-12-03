"""Additional figures for the hypothesis-to-evidence narrative."""
from draw_figures import *
def main():
 d=json.loads((DATA/'detail_evidence.json').read_text(encoding='utf-8'))
 plt.rcParams.update({'font.family':['DejaVu Sans','Malgun Gothic'],'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
 for lang in ['KO','EN']:
  ko=lang=='KO';fig,axes=plt.subplots(1,2,figsize=(10,3.1));fig.subplots_adjust(bottom=.25,wspace=.28)
  for ax,phys in zip(axes,['thermal','mech']):
   for m,lab in [('high_local','A'),('global_local','B'),('conditioned','C')]:
    rows=[v for v in d['validation'] if v['model']==m and v['physics']==phys]
    ax.plot([v['step'] for v in rows],[v['mean'] for v in rows],color=MODEL_COLORS[m],label=lab,marker='o',ms=3)
   ax.set_title(('열' if ko else 'Thermal') if phys=='thermal' else ('역학' if ko else 'Mechanical'));ax.set_xlabel('반복 수' if ko else 'Iteration');ax.set_ylabel('검증 물리 손실' if ko else 'Validation physics loss');ax.grid(alpha=.16)
  fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False);save(fig,'correction_validation_'+lang)
  fig,axes=plt.subplots(2,2,figsize=(8.3,6.4));fig.subplots_adjust(bottom=.13,hspace=.42,wspace=.35)
  for ax,k,title in zip(axes.flat,['global_q','global_s','near_q','near_s'],['열유속','응력','계면 열유속','계면 응력'] if ko else ['Heat flux','Stress','Near flux','Near stress']):
   for group,marker,color,label in [('fresh_ID','o',MODEL_COLORS['high_local'],'ID'),('fresh_OOD15','^',MODEL_COLORS['ritz'],'OOD15')]:
    rr=[v for v in d['paired'] if v['group']==group];ax.scatter([v['B'][k] for v in rr],[v['D'][k] for v in rr],marker=marker,color=color,s=28,label=label)
   limit=max(v['B'][k] for v in d['paired'])*1.06;ax.plot([0,limit],[0,limit],ls='--',color='#999999',lw=1)
   ax.set(xlim=(0,limit),ylim=(0,limit),xlabel='B (%)',ylabel='D (%)',title=title);ax.grid(alpha=.16)
  fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False);save(fig,'paired_cases_'+lang)
 print('Saved four additional editable figures')
if __name__=='__main__':main()
