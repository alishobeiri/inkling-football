"""Measure actual kick animations at pending pass decisions using a replay-only observer."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from fit_first_touch_danger import fit
from kick_request_motion import motion_inputs, probability
from match_store import load_match, save
from measure_first_touch_kick_window import observe, phase, PHASES
from play_crowded_warning import read
from qualify_own_half_outlet_evidence import OUT as PASS

OUT=PASS/'kick-motion-at-the-decision'


def label(job):
    group,path=job
    cache=OUT/group/path.name
    if cache.exists():
        return read(cache)
    api=observe()
    from football_loop import state
    g=load_match(path)
    rows=g['decisions']
    found=[]
    with simulator_slot():
        env,_,ids=setup(g,path)
        try:
            api.football_audit_reset_pose()
            raw=env.reset()[0]
            for t,row in enumerate(rows):
                tag=row.get('hard_game_read',{})
                if (group=='live' and tag.get('pass_situation')=='pending') or (group!='live' and t%5==0):
                    x=motion_inputs(rows,t)
                    if x:
                        assert state(raw,12,g['features'])==row['state']
                        code,frame=phase(api,row['state']['active'])
                        found.append(dict(tick=t,x=x,phase=code,animation_frame=frame))
                raw=env.step(ids[row['action']])[0][0]
            assert state(raw,12,g['features'])==g['final_state']
        finally:
            api.football_audit_reset_pose()
            env.close()
    save(cache,found)
    return found


def main():
    OUT.mkdir(exist_ok=True)
    old=sources()
    test=read(PASS/'design.json')['screen']
    live=[PASS/f'screen-{i}'/'challenger'/f'match-{s}.json' for i,block in enumerate(test,1) for s in block]
    groups=dict(train=old['screen']+old['new'],held=old['confirmation'],live=live)
    assert len({p.name for ps in groups.values() for p in ps})==160
    frozen_json(OUT/'design.json',dict(groups={k:[p.name for p in ps] for k,ps in groups.items()},
        method='Read the carrier’s current native animation before the decision. Fit on 80 older hard games, '
        'evaluate on a separate forty, then test specifically at the pending-kick prompts of the new full-match '
        'challenger. Use only prior buttons and public ball and player motion for prediction. Compare against '
        'elapsed time since the most recent request and the constant training prevalence.'))
    report={}
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        if group=='live':
            for p in {p.parent for p in paths}:
                wait(p/'verified-decisions.json')
        with ProcessPoolExecutor(2) as pool:
            cases=[r for batch in pool.map(label,[(group,p) for p in paths]) for r in batch]
        x=[r['x'] for r in cases]
        y=np.array([r['phase'] in (4,5,6,8) for r in cases],dtype=float)
        if group=='train':
            full=fit(list(zip(x,y,strict=True)))
            age=fit([([v[0], min(v[0],5)],label) for v,label in zip(x,y,strict=True)])
            constant=float(y.mean())
            frozen_json(OUT/'model.json',dict(motion=full,age=age,constant=constant))
        predictions=np.array([probability(v,full) for v in x])
        age_only=np.array([probability([v[0],min(v[0],5)],age) for v in x])
        rates={}
        for key,mask in [('under_30pct',predictions<.3),('over_70pct',predictions>.7)]:
            rates[key]=dict(n=int(mask.sum()),observed=float(y[mask].mean()) if mask.any() else None,
                            predicted=float(predictions[mask].mean()) if mask.any() else None)
        report[group]=dict(n=len(y),active_kicks=int(y.sum()),motions=Counter(PHASES[r['phase']] for r in cases),
            brier={k:float(np.square(p-y).mean()) for k,p in [('motion',predictions),('age',age_only),('constant',constant)]},
            thresholds=rates)
        save(OUT/'results.json',report)
        print(group,report[group],flush=True)


if __name__=='__main__':
    main()
