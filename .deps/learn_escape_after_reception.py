"""Learn an action ranking for a close challenge after the first touch from matched native branches."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from match_store import load_match, save
from carrier_under_pressure import METRICS, UTILITY, vector
from play_crowded_warning import read
from probe_carry_after_reception import CHAMPION, OUT, run

def pack(path, include_routes=False):
    rows = load_match(path)['decisions']
    events = []
    for r in read(OUT/path.name):
        t, original = r['tick'], r['usual']
        keys = list(r['arms'])
        if include_routes:
            from carrying_outlet_routes import allowable_alternative, routes_for_actions
            routes = routes_for_actions(rows,t,keys)
            keys = [k for k in keys if k==original or allowable_alternative(k,routes[k][1])]
        x = np.stack([vector(rows,t,k,r['info']) for k in keys])
        if include_routes:
            x = np.column_stack((x,np.stack([routes[k][0] for k in keys])))
        y = np.array([[r['arms'][k][m] for m in METRICS] for k in keys], dtype=float)
        events.append((original, keys, x-x[keys.index(original)], y, r['seed']))
    return events


def evaluate(rows, weights, cut):
    base = np.zeros(len(METRICS))
    chosen = np.zeros_like(base)
    changes = 0
    for original, keys, x, y, seed in rows:
        values = x @ weights @ UTILITY
        best = int(values.argmax())
        i = keys.index(original)
        j = best if values[best] > cut else i
        changes += i != j
        base += y[i]
        chosen += y[j]
    totals = lambda v: {k:int(i) for k,i in zip(METRICS,v,strict=True)}
    return dict(positions=len(rows), changes=changes, usual=totals(base), chosen=totals(chosen),
                gain_per_opportunity=float((chosen-base)@UTILITY/len(rows)))


def fit_examples(examples, valid):
    x=np.concatenate([v for _,_,v,_,_ in examples])
    y=np.concatenate([v-v[keys.index(k)] for k,keys,_,v,_ in examples])
    gram=x.T@x
    xy=x.T@y
    rows=[]
    models={}
    for l2 in (10.,50.,200.):
        weights=np.linalg.solve(gram+l2*np.eye(x.shape[1]),xy)
        models[l2]=weights
        for cut in (.04,.12,.22):
            rows.append(dict(l2=l2,cut=cut,**evaluate(valid,weights,cut)))
    viable=[r for r in rows if r['changes']>=12]
    best=max(viable or rows,key=lambda r:(r['gain_per_opportunity'],r['cut']))
    weights=models[best['l2']]
    return weights, best, rows


def main():
    old = sources()
    train = old['screen'] + old['new']
    tune = old['confirmation']
    held = {g: sorted(CHAMPION.glob(g+'-*/challenger/match-*.json')) for g in ('screen','confirmation')}
    all_paths = train+tune+sum(held.values(),[])
    assert len({p.name for p in all_paths})==len(all_paths)==200
    frozen_json(OUT/'ranking-design.json', dict(training=[p.name for p in train],tuning=[p.name for p in tune],
        held={g:[p.name for p in paths] for g,paths in held.items()}, metrics=list(METRICS), utility=UTILITY.tolist(),
        method='Fit paired three-second outcome differences for each tested button compared with the usual one, using only observed pressure, motion, ball position, and actions. Choose the regularization and improvement margin on older tuning games. Report the frozen ranking on both forties from the newly selected hard player.'))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run,train+tune))
        examples=[r for batch in pool.map(pack,train) for r in batch]
        valid=[r for batch in pool.map(pack,tune) for r in batch]
    weights,best,rows=fit_examples(examples,valid)
    frozen_json(OUT/'ranking.json',dict(weights=weights.tolist(),cut=best['cut'],l2=best['l2']))
    report=dict(train_positions=len(examples),tune=best,grid=rows,held={})
    for g,paths in held.items():
        for p in paths:wait(OUT/p.name)
        with ProcessPoolExecutor(2) as pool:
            cases=[r for batch in pool.map(pack,paths) for r in batch]
        report['held'][g]=evaluate(cases,weights,best['cut'])
        save(OUT/'ranking-results.json',report)
        print(g,report['held'][g],flush=True)


if __name__=='__main__':
    main()
