"""Redraw publication figures from saved arrays; SVG text/paths stay editable."""
from pathlib import Path
import sys, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
STYLE=json.loads((Path(__file__).parent/'style.json').read_text())
MODEL_COLORS=STYLE['models'];FIELD_CMAP=STYLE['field_cmap'];DIFFERENCE_CMAP=STYLE['difference_cmap']
OUT = ROOT / 'deliverables/figures'
DATA = ROOT / 'deliverables/data'
E = json.loads((DATA / 'evidence.json').read_text(encoding='utf-8'))
M = ['global_local', 'ritz', 'ritz_only']
LABEL = {'global_local': 'B', 'ritz': 'D', 'ritz_only': 'Ritz only'}
FIELDS = ['T','qx','qy','ux','uy','sxx','syy','sxy']
F_LABEL = [r'$T$',r'$q_x$',r'$q_y$',r'$u_x$',r'$u_y$',r'$\sigma_{xx}$',r'$\sigma_{yy}$',r'$\sigma_{xy}$']
FONT = Path('C:/Windows/Fonts/malgun.ttf')
if FONT.exists(): font_manager.fontManager.addfont(str(FONT))


def save(fig, name):
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    svg=OUT/(name+'.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
    # Portable Office preview: outlined labels avoid SVG text-anchor differences.
    preview=ROOT/'runs/publication/vector_previews';preview.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'svg.fonttype':'path'}):
        fig.savefig(preview/(name+'.svg'),bbox_inches='tight')
    fig.savefig(OUT / (name + '.png'), dpi=210, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': ['DejaVu Sans', 'Malgun Gothic'] if FONT.exists() else ['DejaVu Sans'],
        'font.size': 10, 'svg.fonttype': 'none', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.unicode_minus': False,
        'savefig.facecolor': 'white'})
    for lang in ['EN','KO']:
        ko = lang == 'KO'
        fig, ax = plt.subplots(figsize=(7,3.5))
        ax.set_aspect('equal'); ax.set_xlim(-.65,1.7); ax.set_ylim(-.25,1.3); ax.axis('off')
        ax.add_patch(plt.Rectangle((0,0),1,1,fill=False,ec='#253747',lw=1.4))
        ax.add_patch(plt.Circle((.5,.5),.2,fc='#e6e9eb',ec='#253747',lw=1.1))
        ax.text(.5,.5, '$k_i, E_i$\n$(c_x,c_y), R$', ha='center',va='center')
        ax.text(.8,.82,'$k_m, E_m$',ha='center')
        ax.text(-.06,.5,'$T=1$\n$u_x=0$',ha='right',va='center')
        ax.text(1.06,.5,'$T=0$\n$u_x=0$',ha='left',va='center')
        ax.text(.5,1.07,r'$q_y=0,\;u_y=0$',ha='center')
        ax.text(.5,-.12,r'$q_y=0,\;u_y=0$',ha='center')
        ax.text(.5,-.23,('외곽 전체 ' if ko else 'All outer edges: ')+r'$\sigma_{xy}=0$',ha='center',fontsize=9,
                fontfamily='Malgun Gothic' if ko and FONT.exists() else 'DejaVu Sans')
        save(fig,'domain_'+lang)

        for group in ['fresh_ID','fresh_OOD15']:
            fig, axes = plt.subplots(1,2,figsize=(10.2,3.6))
            fig.subplots_adjust(bottom=.26,top=.88,wspace=.32)
            for ax,keys,labels in zip(axes,[['global_q','global_u','global_s'],['near_q','near_s']],
                [['열유속','변위','응력'] if ko else ['Heat flux','Displacement','Stress'],
                 ['계면 열유속','계면 응력'] if ko else ['Near flux','Near stress']]):
                x=np.arange(len(keys)); width=.23
                for i,m in enumerate(M):
                    y=[E['groups'][group][m][k]['mean'] for k in keys]
                    sd=[E['groups'][group][m][k]['sd'] for k in keys]
                    ax.bar(x+(i-1)*width,y,width,color=MODEL_COLORS[m],label=LABEL[m],yerr=sd,capsize=2)
                ax.set_xticks(x,labels); ax.set_ylabel('상대 L2 (%)' if ko else 'Relative L2 (%)')
                ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
                ax.set_ylim(0,ax.get_ylim()[1]*1.08)
            handles,labels=axes[0].get_legend_handles_labels()
            fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,.005),frameon=False)
            save(fig,group+'_'+lang)

        fig,axes=plt.subplots(1,2,figsize=(10,3.6)); fig.subplots_adjust(bottom=.26,wspace=.3)
        for ax,g in zip(axes,['new_ID','new_OOD15']):
            for i,m in enumerate(['high_local','global_local','conditioned']):
                y=[E['abc'][g][m][k]['mean'] for k in ['global_q','global_u','global_s']]
                ax.bar(np.arange(3)+(i-1)*.23,y,.23,label={'high_local':'A','global_local':'B','conditioned':'C'}[m],color=MODEL_COLORS[m])
            ax.set_xticks(range(3),['열유속','변위','응력'] if ko else ['Heat flux','Displacement','Stress'])
            ax.set_ylabel('상대 L2 (%)' if ko else 'Relative L2 (%)')
            ax.set_title(('학습 범위 안' if ko else 'Within training range') if g=='new_ID' else ('물성비 15' if ko else 'Material ratios 15'))
            ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
        h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,frameon=False)
        save(fig,'first_improvement_'+lang)

        history=json.loads((ROOT/'results/gpu_10x/training_history.json').read_text())
        fig,axes=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
        loss_export=[]
        for ax,keys,title in zip(axes,[['thermal_high','mech_high'],['thermal_basis','mech_basis']],
             ['기본 모델' if ko else 'Base models','보정 기저' if ko else 'Correction bases']):
            for k,color in zip(keys,[STYLE['thermal'],STYLE['mechanical']]):
                values=np.array(history[k]); step=100
                xx=np.arange(step,len(values)+1,step)
                yy=np.array([np.median(values[j-step:j]) for j in xx])
                ax.semilogy(xx,yy,color=color,lw=1.2,label=('열' if ko else 'Thermal') if 'thermal' in k else ('역학' if ko else 'Mechanical'))
                loss_export += [{'series':k,'iteration':int(x),'median_loss':float(y),'log10_loss':float(np.log10(y))} for x,y in zip(xx,yy)]
            ax.set_title(title);ax.set_xlabel('반복 횟수' if ko else 'Iteration');ax.set_ylabel('잔차 손실' if ko else 'Residual loss')
            ax.legend(frameon=False);ax.grid(alpha=.16)
        save(fig,'training_'+lang)
        if lang=='EN':
            with (DATA/'loss_100step_medians.csv').open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(loss_export[0]));w.writeheader();w.writerows(loss_export)

    run=ROOT/'results/variational_ritz'; cid='fresh_OOD15_000'
    ref=np.load(run/f'field_{cid}_reference.npz'); truth=ref['Y']; a=ref['a']; xy=ref['xy']
    maps={'FEM':truth, **{LABEL[m]:np.load(run/f'field_{cid}_{m}.npz')['Y'] for m in M}}
    export=np.column_stack([xy]+list(maps.values()))
    np.savetxt(DATA/f'field_{cid}.csv',export,delimiter=',',fmt='%.10g',comments='',
               header=','.join(['x','y']+[m+'_'+f for m in maps for f in FIELDS]))
    (DATA/'field_case.json').write_text(json.dumps({'case':cid,'parameters':a.tolist(),
        'grid':[100,100],'purpose':'visualization only; metrics use FEM centroids',
        'source':f'results/variational_ritz/field_{cid}_*.npz'},indent=2),encoding='utf-8')
    for block,chans in [('thermal',[0,1,2]),('displacement',[3,4]),('stress',[5,6,7]),('part1',[0,1,2,3]),('part2',[4,5,6,7])]:
        fig,axes=plt.subplots(3,len(chans),figsize=(3.0*len(chans),7.0),layout='constrained',squeeze=False)
        for j,c in enumerate(chans):
            lo,hi=np.nanmin(truth[:,c]),np.nanmax(truth[:,c]); levels=np.linspace(lo,hi,41)
            for i,m in enumerate(['FEM','B','D']):
                ax=axes[i,j]
                im=ax.contourf(xy[:,0].reshape(100,100).T,xy[:,1].reshape(100,100).T,
                               maps[m][:,c].reshape(100,100).T,levels=levels,cmap=FIELD_CMAP,extend='both')
                im.set_edgecolor('face')
                ax.add_patch(plt.Circle(a[:2],a[2],fill=False,color='black',lw=.5))
                ax.set_aspect('equal');ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.tick_params(labelsize=8)
                ax.set_title(m+'  '+F_LABEL[c],fontsize=12)
            cb=fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.85,pad=.025,aspect=22)
            cb.set_ticks(np.linspace(lo,hi,3));cb.formatter=FormatStrFormatter('%.2g');cb.update_ticks();cb.ax.tick_params(labelsize=9)
        save(fig,'fields_'+block)
    fig,axes=plt.subplots(2,2,figsize=(7.4,6.5),layout='constrained')
    for j,c in enumerate([1,5]):
        lim=max(np.nanmax(np.abs(maps[m][:,c]-truth[:,c])) for m in ['B','D'])
        for i,m in enumerate(['B','D']):
            ax=axes[i,j]; diff=maps[m][:,c]-truth[:,c]
            im=ax.contourf(xy[:,0].reshape(100,100).T,xy[:,1].reshape(100,100).T,diff.reshape(100,100).T,
                          levels=np.linspace(-lim,lim,41),cmap=DIFFERENCE_CMAP,extend='both')
            im.set_edgecolor('face')
            ax.add_patch(plt.Circle(a[:2],a[2],fill=False,color='black',lw=.5));ax.set_aspect('equal')
            ax.set_title(m+' − FEM  '+F_LABEL[c]); ax.tick_params(labelsize=8)
        cb=fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,aspect=22,pad=.03)
        cb.set_ticks([-lim,0,lim]);cb.formatter=FormatStrFormatter('%.2g');cb.update_ticks()
    save(fig,'signed_differences')
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.0),layout='constrained')
    for i,c in enumerate([1,5]):
        lo,hi=np.nanmin(truth[:,c]),np.nanmax(truth[:,c])
        for j,m in enumerate(['FEM','B','D']):
            ax=axes[i,j]
            im=ax.contourf(xy[:,0].reshape(100,100).T,xy[:,1].reshape(100,100).T,maps[m][:,c].reshape(100,100).T,
                          levels=np.linspace(lo,hi,41),cmap=FIELD_CMAP,extend='both')
            im.set_edgecolor('face')
            ax.add_patch(plt.Circle(a[:2],a[2],fill=False,color='black',lw=.6))
            ax.set_aspect('equal');ax.set_title(m+'  '+F_LABEL[c],fontsize=15)
            ax.set_xticks([0,.5,1]);ax.set_yticks([0,.5,1]);ax.tick_params(labelsize=11)
        cb=fig.colorbar(im,ax=axes[i,:],location='right',shrink=.82,aspect=18,pad=.02)
        cb.set_ticks(np.linspace(lo,hi,4));cb.formatter=FormatStrFormatter('%.2g');cb.update_ticks();cb.ax.tick_params(labelsize=12)
    save(fig,'slide_fields')
    print('Saved',len(list(OUT.glob('*.svg'))),'editable SVG figures and PNG previews')


if __name__=='__main__': main()
