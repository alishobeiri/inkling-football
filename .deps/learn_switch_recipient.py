"""Fit on native handoffs, predict the actually selected defender on two disjoint sets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import dist
import sys

import numpy as np

from check_second_defender_switch import OUT as NATIVE
from compare_clean_defenses import frozen_json
from match_store import load_match
from play_crowded_warning import read
from shot_preparation import metres
from study_second_defender import OUT,files
from switch_recipient_forecast import candidates,probabilities

DEST = OUT / 'predict-selected-shirt'
CUT = .70


def get_rows(path, stage):
    from_native = read(NATIVE/stage/path.name)
    game = load_match(path)
    rows = []
    for rec in from_native:
        s = game['decisions'][rec['tick']]['state']
        actual = rec['arms']['switch']['next']
        assert s['active'] == rec['tag']['actor'] and s['ours_active'][actual]
        rows.append((s,rec,actual))
    return rows


def fit(rows):
    allx = [candidates(s) for s, _, _ in rows]
    xflat = np.array([v for by_n in allx for v in by_n.values()])
    mean,scale = xflat.mean(0),np.maximum(.1,xflat.std(0))
    x = np.zeros((len(rows),11,len(mean)))
    mask = np.zeros((len(rows),11),dtype=bool)
    for i,xs in enumerate(allx):
        for shirt,v in xs.items():
            x[i,shirt] = np.clip((v-mean)/scale,-5,5)
            mask[i,shirt] = True
    target = np.zeros_like(mask,dtype=float)
    target[np.arange(len(rows)), [n for _,_,n in rows]] = 1
    weights = np.zeros(len(mean))
    for _ in range(35):
        logits = np.where(mask, x@weights, -1.e4)
        p = np.exp(logits-logits.max(1,keepdims=True))
        p /= p.sum(1,keepdims=True)
        gradient = np.einsum('rnf,rn->f',x,p-target) + 4*weights
        centered = x - np.einsum('rn,rnf->rf',p,x)[:,None,:]
        hessian = np.einsum('rnf,rn,rng->fg',centered,p,centered) + 4*np.eye(len(mean))
        step = np.linalg.solve(hessian,gradient)
        # Backtrack if a Newton step would raise the penalized loss.
        def loss(w):
            scores = np.where(mask, x@w, -1.e4)
            maximum = scores.max(1, keepdims=True)
            log_z = maximum[:,0] + np.log(np.exp(scores-maximum).sum(1))
            return (log_z-(scores*target).sum(1)).sum()+2*(w@w)
        rate = 1.
        while rate > .0001 and loss(weights-rate*step) > loss(weights):
            rate /= 2
        weights -= rate*step
        if np.max(np.abs(rate*step)) < 1.e-6:
            break
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights.tolist(),target_threshold=CUT)


def report(rows, model):
    counts = Counter()
    metrics = {n:Counter() for n in ['always_keep','always_switch','forecast_gate']}
    calibration = {str(t):dict(rows=0,exact=0,predicted_sum=0.) for t in (0,.5,.7,.85)}
    brier = []
    for s, rec, actual in rows:
        f = rec['tag']
        p = probabilities(s,model)
        ranked = sorted(p,key=p.get,reverse=True)
        candidate = f['target']
        nearest = min((dist(metres(s['ours'][n]),metres(s['ball'])),n) for n,on in enumerate(s['ours_active']) if on and n not in (0,f['actor']))[1]
        gate = p[candidate] >= CUT
        counts.update(positions=1, predicted_first=ranked[0]==actual, predicted_top_two=actual in ranked[:2],
                      nearest_other=nearest==actual, projected_runner=candidate==actual,
                      high_target=gate, high_correct=gate and candidate==actual, kept_same=actual==f['actor'])
        t = max(t for t in (0,.5,.7,.85) if p[candidate]>=t)
        bucket = calibration[str(t)]
        bucket['rows']+=1
        bucket['exact']+=actual==candidate
        bucket['predicted_sum']+=p[candidate]
        brier.append((p[candidate]-(candidate==actual))**2)
        for name, arm in [('always_keep','current'),('always_switch','switch'),('forecast_gate','switch' if gate else 'current')]:
            z = rec['arms'][arm]
            metrics[name].update(secured=z['secured'],regained=z['regained'],target_next=z['next']==candidate)
    return dict(counts=counts, target_brier=float(np.mean(brier)),calibration=calibration, fixed_followup=metrics)


def main(stage):
    DEST.mkdir(exist_ok=True)
    if stage=='design':
        frozen_json(DEST/'design.json',dict(training='First 40 fixtures. Labels are the shirt selected on the tick after a real native switch.',
            features='All active players including the keeper and incumbent, their motion, angle to ball flight, current distance and four projection times.',
            decision='Fix conditional logistic regression with L2 penalty four. Rank every active teammate. Use the projected best runner only when his estimated probability of being selected is at least 70%. Evaluate exact shirt, top two, calibration, and both fixed-follow-up and independently reacting five-second recovery on untouched matches.'))
        return
    paths=files()[stage]
    with ProcessPoolExecutor(3) as pool:
        rows=[r for batch in pool.map(partial(get_rows,stage=stage),paths) for r in batch]
    if stage=='train':
        frozen_json(DEST/'model.json',fit(rows))
    scores=report(rows,read(DEST/'model.json'))
    frozen_json(DEST/(stage+'.json'),scores)
    print(stage,scores['counts'],scores['fixed_followup'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
