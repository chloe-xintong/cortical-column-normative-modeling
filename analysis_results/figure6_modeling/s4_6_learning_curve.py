"""Post hoc S4-6 learning curves; see S4_6_PLAN.md."""
import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_results.figure6_modeling import pca_n, task4, v4z

OUT = Path(__file__).parent / 'outputs' / 's4_6'
SEED = 20261209
NS = (5, 10, 15, 20, 25, 30)
FRACTIONS = (.25, .5, .75, 1.)


def metrics(z, lp, older, age):
    rows = []
    for label, sel in [('all', older), ('70-78', older & (age >= 70) & (age <= 78))]:
        zz, ll = z[sel], lp[sel]
        valid = np.isfinite(zz) & np.isfinite(ll)
        values = zz[valid]
        rows.append(dict(group=label, n_participants=int(sel.sum()), n_values=len(values),
                         coverage_pm2=np.mean(np.abs(values) <= 2), upper_tail=np.mean(values > 2),
                         lower_tail=np.mean(values < -2), mean_log_density=np.mean(ll[valid])))
    return rows


def sample_stratified(pool, bands, fraction, rng):
    if fraction == 1:
        return pool.copy()
    labels, counts = np.unique(bands[pool], return_counts=True)
    target = round(len(pool) * fraction)
    exact = counts * target / len(pool)
    take = np.floor(exact).astype(int)
    order = np.argsort(-(exact - take), kind='stable')
    take[order[:target - take.sum()]] += 1
    return np.sort(np.concatenate([rng.choice(pool[bands[pool] == label], n, replace=False)
                                    for label, n in zip(labels, take)]))


def run():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    c = v4z.cohort(False)
    ly = task4.transform_profiles(c['y'], 'log')
    young, older = np.flatnonzero(~c['older']), c['older']
    mu37 = pca_n.node_mean(ly[young])
    p37, frac37 = pca_n.pca_basis(ly[young] - mu37)
    mu193 = pca_n.node_mean(ly)
    p193, frac193 = pca_n.pca_basis(ly - mu193)
    rng = np.random.default_rng(SEED)
    a = []
    for n in NS:
        for repeat in range(200):
            sub = rng.choice(young, n, replace=False)
            mu = pca_n.node_mean(ly[sub])
            p, _ = pca_n.pca_basis(ly[sub] - mu)
            for ref, basis in [('young37', p37), ('all193', p193)]:
                for j in range(3):
                    a.append(dict(n=n, repeat=repeat, reference=ref, pc=j+1,
                                  abs_cosine=float(abs(np.dot(p[:, j], basis[:, j])))))
        print('A n', n, 'elapsed', round(time.monotonic()-start, 1), flush=True)
    adf = pd.DataFrame(a)
    adf.to_csv(OUT / 'basis_repeats.csv', index=False)
    asum = adf.groupby(['n','reference','pc']).abs_cosine.agg(median='median',p05=lambda x:x.quantile(.05)).reset_index()
    asum.to_csv(OUT / 'basis_summary.csv', index=False)

    scores = ly @ p37
    folds = v4z.folds(c['age'])
    knots = v4z.spline_knots(c['age'])
    bands = np.array([v4z.age_band(age) for age in c['age']])
    weights = {'pooled_5mm': c['weights'], 'unpooled': np.eye(c['weights'].shape[0])}
    rng = np.random.default_rng(SEED)
    records, fold_records = [], []
    for fraction in FRACTIONS:
        for repeat in range(1 if fraction == 1 else 50):
            predictions = {name: (np.full(scores.shape, np.nan, dtype=np.float32),
                                  np.full(scores.shape, np.nan, dtype=np.float32)) for name in weights}
            gammas = {name: [] for name in weights}
            train_sizes = []
            for k in range(5):
                pool = np.flatnonzero(folds != k)
                train = sample_stratified(pool, bands, fraction, rng)
                test = np.flatnonzero((folds == k) & older)
                train_sizes.append(len(train))
                xtrain = v4z.design(c, train, 'Z2', knots)
                xtest = v4z.design(c, test, 'Z2', knots)
                for name, w in weights.items():
                    model = v4z.fit_candidate(scores[train], xtrain, c['age'][train], w, True, 'raw')
                    z, lp = v4z.predict(model, scores[test], xtest, c['age'][test], 'raw')
                    predictions[name][0][test] = z
                    predictions[name][1][test] = lp
                    gamma = float(np.nanmedian(model['gamma']))
                    gammas[name].append(model['gamma'].ravel())
                    fold_records.append(dict(fraction=fraction, repeat=repeat, fold=k, pooling=name,
                                             n_train=len(train), n_young=int((~older[train]).sum()),
                                             n_older=int(older[train].sum()), gamma_median=gamma))
            for name, (z, lp) in predictions.items():
                gamma_median = float(np.nanmedian(np.concatenate(gammas[name])))
                for row in metrics(z, lp, older, c['age']):
                    records.append(dict(fraction=fraction, repeat=repeat, pooling=name,
                                        n_train_mean=float(np.mean(train_sizes)), gamma_median=gamma_median, **row))
            if repeat % 10 == 0:
                print('B fraction', fraction, 'repeat', repeat, 'elapsed', round(time.monotonic()-start, 1), flush=True)
        pd.DataFrame(records).to_csv(OUT / 'model_repeats.csv', index=False)
        pd.DataFrame(fold_records).to_csv(OUT / 'model_folds.csv', index=False)
    bdf = pd.DataFrame(records)
    summary = bdf.groupby(['fraction','pooling','group']).agg(
        n_train_mean=('n_train_mean','median'), n_participants=('n_participants','median'),
        n_values=('n_values','median'), gamma_median=('gamma_median','median'),
        coverage_median=('coverage_pm2','median'), coverage_p05=('coverage_pm2',lambda x:x.quantile(.05)),
        coverage_p95=('coverage_pm2',lambda x:x.quantile(.95)),
        upper_tail_median=('upper_tail','median'), lower_tail_median=('lower_tail','median'),
        log_density_median=('mean_log_density','median'),
        log_density_p05=('mean_log_density',lambda x:x.quantile(.05)),
        log_density_p95=('mean_log_density',lambda x:x.quantile(.95))).reset_index()
    summary.to_csv(OUT / 'model_summary.csv', index=False)
    pd.DataFrame({'pc':[1,2,3], 'abs_cosine_young37_vs_all193':np.abs((p37*p193).sum(0)),
                  'young_variance_fraction':frac37[:3], 'all193_variance_fraction':frac193[:3]}).to_csv(
                      OUT / 'basis_references.csv', index=False)
    plot(asum, summary)
    (OUT / 'run_metadata.json').write_text(json.dumps(dict(seed=SEED, plan_commit='8202d0f',
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        elapsed_seconds=time.monotonic()-start, n_young=len(young), n_older=int(older.sum()),
        repeats_A=200, repeats_B=50, fractions=FRACTIONS),indent=2))


def plot(a, b):
    fig = plt.figure(figsize=(13, 5.4), layout='constrained')
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.45])
    axa = fig.add_subplot(outer[0])
    colors = ['#2166ac','#b2182b','#4d9221']
    for j, color in zip((1,2,3), colors):
        for ref, style in [('young37','-'),('all193','--')]:
            d = a[(a.pc==j)&(a.reference==ref)].sort_values('n')
            axa.plot(d.n,d['median'],style,color=color,label=f'PC{j} / {ref}')
            axa.plot(d.n,d.p05,style,color=color,alpha=.35,linewidth=1)
    axa.set(xlabel='Young CN in PCA fit (n)',ylabel='Absolute loading cosine',title='A  PCA basis')
    axa.set_ylim(0,1.03); axa.legend(fontsize=7,ncol=2)
    right=outer[1].subgridspec(2,1,hspace=.08)
    axc=fig.add_subplot(right[0]); axl=fig.add_subplot(right[1],sharex=axc)
    axc.axhspan(.935,.970,color='#e6e6e6',label='Acceptance range')
    for name,color in [('pooled_5mm','#2166ac'),('unpooled','#b2182b')]:
        for group,style in [('all','-'),('70-78','--')]:
            d=b[(b.pooling==name)&(b.group==group)].sort_values('n_train_mean')
            axc.plot(d.n_train_mean,d.coverage_median,style,color=color,marker='o',label=f'{name} / {group}')
            axl.plot(d.n_train_mean,d.log_density_median,style,color=color,marker='o')
    axc.set(ylabel='±2 coverage',title='B  Z2 training size');axc.legend(fontsize=7,ncol=2)
    axl.set(xlabel='Mean training n across folds (young + older CN)',ylabel='Mean log predictive density')
    fig.savefig(OUT/'FigS4_6_learning_curves.png',dpi=250)
    fig.savefig(OUT/'FigS4_6_learning_curves.pdf')
    plt.close(fig)


if __name__ == '__main__':
    run()
