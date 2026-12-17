"""Aggregate frozen-test MNIST runs over training seeds, with a source-indexed CSV."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_rows(directory, name='metrics.json'):
    return json.loads((directory/name).read_text(encoding='utf-8'))


def mean_sd(values):
    a=np.asarray(values,dtype=float)
    return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),per_seed=a.tolist())


def summary(root,out,suffix):
    baseline=root/f'mnist_baseline{suffix}'
    sources={
        'original':load_rows(baseline),
        'decay':load_rows(root/f'mnist_type1_decay{suffix}'),
        'extension':load_rows(root/f'mnist_extension{suffix}'),
        'type2':load_rows(root/f'mnist_type2_latent{suffix}'),
    }
    schedules={
        'M1':('decay','M1'), 'M1_no_decay':('original','M1'), 'M2':('original','M2'),
        'M2_no_latent':('type2','without_latent'), 'M2_init_only':('type2','init_only'),
        'M3':('original','M3'), 'M3_sample_warm':('original','M3_sample_warm'),
        'M4':('original','M4'), 'M6':('extension','M6'), 'M6_ridge':('extension','M6_ridge'),
    }
    methods={f'{outname}_{t}':(source,f'{inname}_{t}')
             for outname,(source,inname) in schedules.items() for t in (3,12,30)}
    methods.update({k:('extension',k) for k in ('M5','M5_ridge')})
    seeds=[610,611,612,613,614]
    assert all([r['seed'] for r in rows]==seeds for rows in sources.values())
    seed_rows=[]
    for method,(source,name) in methods.items():
        for record in sources[source]:
            gen=record['generation'][name]
            assert gen['finite']==gen['n']
            grouped=gen['by_tag']
            seed_rows.append(dict(
                method=method,seed=record['seed'],n=gen['n'],accuracy=gen['accuracy'],kid=gen['kid'],
                spread=np.mean([g['within_spread'] for g in grouped]),
                covariance_error=np.mean([g['class_cov_fro'] for g in grouped]),
                nearest=gen['nearest_training_feature_median'],distinct_neighbors=gen['distinct_nearest_training'],
                duplicates=gen['pixel_duplicates_after_rounding'],outside_pixels=gen['outside_pixel_range'],
                feature_centers_hit=np.mean([np.count_nonzero(g['train_feature_cluster_hist']) for g in grouped]),
                outside_feature_radius=sum(g['outside_feature_radius'] for g in grouped)/gen['n'],
                missing_mae=gen.get('missing_mae'),missing_mse=gen.get('missing_mse'),
                class_mean_mae=gen.get('class_mean_mae'),zero_fill_mae=gen.get('missing_zero_mae')))
    out.mkdir(exist_ok=False)
    with (out/'per_seed.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=seed_rows[0]); writer.writeheader(); writer.writerows(seed_rows)
    stats={}
    for method in methods:
        group=[r for r in seed_rows if r['method']==method]
        stats[method]={k:mean_sd([r[k] for r in group]) for k in group[0] if k not in ('method','seed') and group[0][k] is not None}
    paired=load_rows(root/f'mnist_summary{suffix}','paired.json')
    assert [r['seed'] for r in paired]==seeds
    long={}
    for method in ('M1','M2','M3','M4','M6','M6_ridge'):
        long[method]={}
        for t in (30,90):
            runs=[next(r for r in p['long_budget'] if r['method']==method and r['time']==t) for p in paired] if method!='M1' else [
                next(r for r in p['long'] if r['time']==t) for p in sources['decay']]
            assert all(q['finite']==q['n'] for q in runs)
            long[method][t]={k:mean_sd([q[k] for q in runs]) for k in ('accuracy','speed_median','steps')}
            if method=='M4':
                long[method][t]['missing_mae']=mean_sd([q['missing_mae'] for q in runs])
    fixed_control=load_rows(root/f'mnist_latent_control{suffix}')
    latent_control={t:{k:sum(r[k] for r in fixed_control if r['time']==t)
                       for k in ('n','matched','mismatched','rescued','worsened')} for t in (30,90)}
    forward={k:mean_sd([r['model'][i]['test_forward'] for r in sources['original']])
             for i,k in enumerate(('M1','M2','M3'))}
    info=dict(groups=stats,long_budget=long,forward=forward,latent_control=latent_control)
    (out/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')

    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for name,color in [('M1','#778899'),('M2','#008D88'),('M3','#3D6BA6'),('M6','#CD653F')]:
        t=np.array((3,12,30))
        average=np.array([stats[f'{name}_{i}']['accuracy']['mean'] for i in t])
        sd=np.array([stats[f'{name}_{i}']['accuracy']['sd'] for i in t])
        axes[0].errorbar(t,average,yerr=sd,marker='o',capsize=3,label=name,color=color)
        probe=np.array([long[name][i]['accuracy']['mean'] for i in (30,90)])
        axes[1].plot((30,90),probe,marker='o',label=name,color=color)
    axes[0].set(xlabel='Inference time (simulated s)',ylabel='Target digit accuracy',title='120 preselected draws per seed',ylim=(0,1))
    axes[1].set(xlabel='Inference time (simulated s)',title='Paired 30-draw subset per seed',ylim=(0,1),xticks=(30,90))
    axes[0].legend(frameon=False)
    for color,pre,post,label in (('#CD653F','M5','M6_30','Native decoder'),('#267E66','M5_ridge','M6_ridge_30','Linear readout')):
        for a,b in zip(stats[pre]['kid']['per_seed'],stats[post]['kid']['per_seed']):
            axes[2].plot((0,1),(a,b),marker='o',color=color,alpha=.36)
        axes[2].plot((0,1),[stats[m]['kid']['mean'] for m in (pre,post)],marker='o',color=color,label=label)
    axes[2].set(ylabel='KID in independent features (lower is closer)',title='Same latent draws before / after PC',
                xticks=(0,1),xticklabels=('Decode','+ PC at 30 s'))
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.14)
    fig.savefig(out/'comparison.png',dpi=170)
    plt.close(fig)
    with np.load(baseline/'images_610.npz') as b:
        idx=np.arange(10)*(len(b['target'])//10)
        hidden=b['hidden']
        observed=b['M4_true'][idx].copy()
        observed[:,hidden]=0
        fill=b['M4_true'][idx].copy()
        fill[:,hidden]=b['M4_class_mean'][idx][:,hidden]
        views={'True test image':b['M4_true'][idx],'Visible pixels':observed,
               'Class mean fill':fill,'M4 3 s':b['M4_3'][idx],'M4 30 s':b['M4_30'][idx]}
    fig,axes=plt.subplots(len(views),10,figsize=(11,5.5),layout='constrained')
    for row,(name,values) in enumerate(views.items()):
        for digit,im in enumerate(values):
            ax=axes[row,digit]
            ax.imshow(im.reshape(28,28),cmap='gray',vmin=0,vmax=1)
            ax.set(xticks=[],yticks=[])
            if digit==0:
                ax.set_ylabel(name,rotation=0,ha='right',fontsize=8)
            if row==0:
                ax.set_title(str(digit),fontsize=10)
    fig.savefig(out/'completion_610.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--suffix',default='')
    args=p.parse_args()
    summary(args.root.resolve(),args.out.resolve(),args.suffix)
