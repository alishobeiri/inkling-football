"""Estimate whether a ground outlet will reach a teammate and survive the next five seconds."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from collections import Counter
import numpy as np

from compare_clean_defenses import frozen_json
from play_crowded_warning import read
from rank_settled_regain import DEST as ORIGINAL,labels
from settled_regain_outlet import secure_pass
from study_second_defender import files,BASE

OUT=ORIGINAL/'secure-ground-outlets'


def fit(rows):
    xs=[];ys=[]
    for r in rows:
        x=np.array(list(r['x'].values()))
        y=np.array([[int(a['linked'] and not a['lost']),int(a['lost']),int(a['advanced'])] for a in r['arms'].values()])
        xs.extend((x-x.mean(0))/np.sqrt(len(x)))
        ys.extend((y-y.mean(0))/np.sqrt(len(y)))
    x,y=np.asarray(xs),np.asarray(ys)
    scale=np.maximum(.08,np.sqrt((x*x).sum(0)/len(rows)))
    z=x/scale
    weights=np.linalg.solve(z.T@z+40*np.eye(z.shape[1]),z.T@y)
    return dict(scale=scale.tolist(),weights=weights.T.tolist(),minimum_outlet_gain=.04,maximum_added_loss=0.)


def evaluate(rows,model):
    totals={k:Counter() for k in ('ordinary','ground')}
    for r in rows:
        original=r['original']
        pick=secure_pass(r['x'],original,model)
        for name,k in [('ordinary',original),('ground',pick or original)]:
            a=r['arms'][k]
            totals[name].update(changes=k!=original,secure_outlet=a['linked'] and not a['lost'],linked=a['linked'],
                                lost=a['lost'],advanced=a['advanced'],gf=a['gf'],ga=a['ga'])
    return dict(n=len(rows),totals=totals)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(evidence='On the two diagnostic held sets from the previous ranking, ground-pass recommendations added eight teammate outlets each, but produced three fewer turnovers on one set and three more on the other.',
        targets='Fit the chance of a teammate outlet without an opponent possession, the chance of a turnover, and eight-metre progress on paired actions. Fit only the first forty original fixtures. Offer a legal ground pass only when projected outlet success increases by at least 0.04 and estimated loss does not increase. Rank candidates by secure outlet benefit minus 1.5 times added loss plus 0.15 times added progress. Previous physical fixtures are diagnostic. Full independently reacting evaluation uses new match seeds.'))
    for stage,ps in files().items():
        with ProcessPoolExecutor(3) as pool:
            rows=[r for group in pool.map(partial(labels,stage=stage),ps) for r in group]
        if stage=='train':
            model=dict(secure_heads=fit(rows),receiver_heads=read(BASE/'receiver-at-contact/model.json')['teammate']['heads'])
            frozen_json(OUT/'model.json',model)
        report=evaluate(rows,read(OUT/'model.json')['secure_heads'])
        frozen_json(OUT/(stage+'.json'),report)
        print(stage,report,flush=True)


if __name__=='__main__':main()
