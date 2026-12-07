"""Fit the paired value of one defensive move and score the frozen policy on unseen matches."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

from compare_clean_defenses import frozen_json
from match_store import save
from play_crowded_warning import read
from replay_second_defender import OUT as BRANCHES
from study_second_defender import OUT, files
from support_role_value import SYSTEM, features, recommended

DEST = OUT / 'learned-role-values'
THRESHOLDS = (.08, .16, .32)
TERMS = ('gf', 'ga', 'secured', 'deep_opponent')


def paired_return(arm, score):
    return (arm['gf'] - arm['ga'] - int(score[1] == 0 and arm['ga'] > 0)
            + .25 * arm['secured'] - .125 * arm['deep_opponent'])


def fit(rows, training_return=paired_return):
    heads = {}
    for role in ('step','cover'):
        eligible = [r for r in rows if r['tag'][role] != r['tag']['original']]
        assert len(eligible) >= 30
        x = np.array([features(r['tag'],r['score']) for r in eligible])
        y = np.array([training_return(r['arms'][r['tag'][role]],r['score'])
                      - training_return(r['arms'][r['tag']['original']],r['score']) for r in eligible])
        mean = x.mean(0)
        scale = np.maximum(x.std(0), .15)
        z = np.column_stack([np.ones(len(y)),np.clip((x-mean)/scale, -3, 3)])
        # Shrink both mean and geometric effects toward the incumbent at zero advantage.
        reg = np.diag([12] + [40] * x.shape[1])
        w = np.linalg.solve(z.T @ z + reg, z.T @ y)
        heads[role] = dict(mean=mean.tolist(), scale=scale.tolist(), weights=w[1:].tolist(), bias=float(w[0]), n=len(y))
    return heads


def score(rows, model):
    totals = {k:Counter() for k in ('original','ranked','factual_choice')}
    delta = []
    for r in rows:
        tag = r['tag']
        recommendation = recommended(tag, r['score'], model)
        proposed = tag[recommendation[0]] if recommendation else tag['original']
        for label, key in [('original',tag['original']),('ranked',proposed),('factual_choice',r['chosen'])]:
            arm = r['arms'][key]
            totals[label].update({k:arm[k] for k in TERMS})
            totals[label]['changed'] += key != tag['original']
            totals[label]['reward'] += paired_return(arm, r['score'])
        d = paired_return(r['arms'][proposed], r['score']) - paired_return(r['arms'][tag['original']],r['score'])
        delta.append([r['seed'],d])
    return totals, delta


def by_game(values):
    grouped = Counter()
    for seed,v in values:
        grouped[seed] += v
    return np.array(list(grouped.values()))


def assess(rows, model):
    totals, delta = score(rows,model)
    a,b = totals['original'],totals['ranked']
    g = by_game(delta)
    rng = np.random.default_rng(322659)
    lo,hi = np.quantile(g[rng.integers(0,len(g),size=(5000,len(g)))].mean(1),[.025,.975])
    qualified = (b['changed']>=8 and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga']
                 and b['secured']>=a['secured'] and b['reward']>a['reward'])
    return dict(positions=len(rows), fixtures=len(g), totals=totals,
                gain_per_fixture=float(g.mean()), interval_per_fixture=[float(lo),float(hi)],qualified=qualified)


def load(stage):
    paths = sorted((BRANCHES/stage).glob('seed-*.json'))
    assert len(paths) == 40
    return [r for p in paths for r in read(p)['records']]


def main(stage):
    DEST.mkdir(exist_ok=True)
    if stage == 'design':
        frozen_json(DEST/'design.json', dict(inputs='Current challenge, distances, cover, ball state, ordinary direction and score.',
            reward='20-second goals for minus against, minus one more for losing a clean sheet, plus 0.25 for a settled regain and minus 0.125 if the opponent has deep possession in five seconds.',
            method='Fit ridge regressions of taking each different role instead of the original button from the identical position. Use five folds grouped by match on the training forty to choose one of three minimum gains. Higher cut wins ties. Freeze before evaluating either held forty. To enter a full-match trial require at least eight changes, no worse goals against, goal difference or settled regains and greater total reward on both held sets.'))
        return
    if stage == 'train':
        rows = load('train')
        seeds = sorted({r['seed'] for r in rows})
        rng = np.random.default_rng(8442)
        rng.shuffle(seeds)
        folds = {s:i%5 for i,s in enumerate(seeds)}
        out = {cut:[] for cut in THRESHOLDS}
        for i in range(5):
            heads = fit([r for r in rows if folds[r['seed']]!=i])
            test = [r for r in rows if folds[r['seed']]==i]
            for cut in THRESHOLDS:
                _,d = score(test, dict(heads=heads,threshold=cut))
                out[cut].extend(d)
        cv = {cut:float(by_game(values).mean()) for cut,values in out.items()}
        cut = max(THRESHOLDS,key=lambda c:(cv[c],c))
        model = dict(system=SYSTEM, heads=fit(rows), threshold=cut,
                     cross_validated_gain={str(c):v for c,v in cv.items()})
        frozen_json(DEST/'model.json',model)
        print('train', cv, cut, flush=True)
        return
    model = read(DEST/'model.json')
    report = assess(load(stage),model)
    frozen_json(DEST/(stage+'.json'),report)
    print(stage,report,flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
