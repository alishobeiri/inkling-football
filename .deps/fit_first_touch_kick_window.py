"""Check whether raw observations and the current avatar pose predict a real kick."""
from concurrent.futures import ProcessPoolExecutor
from math import exp
import numpy as np

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from first_touch_danger import log_odds
from fit_first_touch_danger import fit
from match_store import save
from measure_first_touch_kick_window import OUT,PHASES
from play_crowded_warning import read


def predictors(r,pose):
    xs=r['x'][:]
    if pose:
        phase,frame=r['phase']
        xs += [float(phase==v) for v in (1,2,3,11,12,13)]+[min(60,frame)/20,r['body_facing']]
    return xs


def run():
    wait(OUT/'train.json')
    root=OUT/'kick-estimate';root.mkdir(exist_ok=True)
    frozen_json(root/'design.json',dict(method='Fit two fixed-penalty logistic regressions exclusively on the first forty matches, predicting native kick contact before another player touches the ball. Compare normal raw game observations with the same features plus the current avatar animation and facing. Score actual physical labels in the two separate groups of forty.'))
    result={}
    for name in ('train','validation','confirmation'):
        wait(OUT/(name+'.json'))
        rows=[r for p in sorted((OUT/name).glob('match-*.json')) for r in read(p)]
        y=np.array([r['arms']['immediate']['kicked'] for r in rows],dtype=float)
        if name=='train':
            models={kind:fit([(predictors(r,pose),int(v)) for r,v in zip(rows,y)]) for kind,pose in [('raw',False),('pose',True)]}
            baseline=float(y.mean())
            frozen_json(root/'models.json',dict(models=models,rate=baseline))
        stats={}
        for kind,pose in [('raw',False),('pose',True)]:
            ps=np.array([1/(1+exp(-log_odds(predictors(r,pose),models[kind]))) for r in rows])
            groups=np.array_split(ps.argsort(),3)
            stats[kind]=dict(brier=float(((ps-y)**2).mean()),tiers=[dict(n=len(ix),actual=int(y[ix].sum()),
                             expected=round(float(ps[ix].sum()),2)) for ix in groups])
        result[name]=dict(n=len(y),kicks=int(y.sum()),constant_brier=float(((y-baseline)**2).mean()),models=stats)
        print(name,result[name],flush=True)
    save(root/'calibration.json',result)


if __name__=='__main__':run()
