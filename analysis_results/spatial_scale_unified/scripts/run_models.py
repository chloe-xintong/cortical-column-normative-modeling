"""Run one transform/scale/repeat, or one ico4 diagnostic variant/repeat."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, CONFIG, SCALES, INPUTS, cohort, load_matrix, fit_outer, digest

DIAGNOSTICS = ['intercept_only','old_alpha'] + [f'{t}_{b}' for t in ['log','raw'] for b in ['pial','middle','white']]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--task',type=int,required=True)
    p.add_argument('--diagnostics',action='store_true')
    args=p.parse_args()
    if args.diagnostics:
        if args.task>=161:
            variant,repeat=['median_imputation','inner_mae'][(args.task-161)//20],(args.task-161)%20
        elif args.task==160:
            variant,repeat='old_split',0
        else:
            variant,repeat=DIAGNOSTICS[args.task//20],args.task%20
        scale='ico4'; transform='raw' if variant.startswith('raw_') else 'log'
        depths = {'pial':list(range(4)), 'middle':list(range(4,17)), 'white':list(range(17,21))}.get(variant.split('_')[-1])
        out=ROOT/'outputs/diagnostics'/variant/f'repeat_{repeat:02d}'
        analyses=['primary']
    else:
        transform=['log','raw'][args.task//160]
        scale=SCALES[(args.task%160)//20];repeat=args.task%20
        variant='unified'; depths=None
        out=ROOT/'outputs/models'/transform/scale/f'repeat_{repeat:02d}'
        analyses=['primary','thickness_adjusted']
    if (out/'run_metadata.json').exists():
        meta=json.loads((out/'run_metadata.json').read_text())
        if meta.get('status')=='complete' and meta['config_sha256']==digest(CONFIG):
            print('already complete',out,flush=True); return
        raise RuntimeError('Existing output has different configuration')
    out.mkdir(parents=True,exist_ok=True)
    start=time.time(); c=cohort();x=load_matrix(scale,transform)
    inputs=json.loads((INPUTS/'run_metadata.json').read_text())
    assert inputs['config_sha256']==digest(CONFIG)
    assert digest(INPUTS/f'{scale}_{transform}.npy')==inputs['matrix_sha256'][f'{scale}_{transform}.npy']
    frames=[];curves=[];splits=[]
    for analysis in analyses:
        for fold in range(5):
            frame,curve,split=fit_outer(x,c,repeat,fold,analysis,
                intercept_only=variant=='intercept_only',old_alpha=variant=='old_alpha',
                old_split=variant=='old_split',depths=depths,median=variant=='median_imputation',inner_mae=variant=='inner_mae')
            frames.append(frame.assign(scale=scale,md_transform=transform,variant=variant))
            curves.append(curve.assign(scale=scale,md_transform=transform,variant=variant))
            splits.append(split)
            print(f'{scale} {transform} {variant} repeat={repeat} {analysis} fold={fold} elapsed={time.time()-start:.1f}s',flush=True)
    frame=pd.concat(frames,ignore_index=True)
    assert not frame.duplicated(['analysis','subject_id']).any()
    assert frame.groupby('analysis').size().eq(196).all()
    frame.to_csv(out/'oof_predictions.csv',index=False)
    pd.concat(curves).to_csv(out/'inner_alpha_curves.csv',index=False)
    (out/'splits.json').write_text(json.dumps(splits)+'\n')
    meta={'status':'complete','config_sha256':digest(CONFIG),'scale':scale,'md_transform':transform,
          'variant':variant,'repeat':repeat,'depth_indices':depths or list(range(21)),
          'input_manifest_sha256':digest(INPUTS/'run_metadata.json'),
          'diagnostic_plan_sha256':digest(ROOT/'diagnostic_plan.json'),
          'source_sha256':{p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('common.py')]},
          'elapsed_seconds':time.time()-start}
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
