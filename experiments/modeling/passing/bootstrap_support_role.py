"""Learn which movement helps from an observed five-second transition plus a frozen critic."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import monotonic,sleep
import numpy as np

from calibrate_cover_critic import DEST
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_support_role_value import assess,by_game,fit,paired_return,score
from match_store import load_match,save
from play_crowded_warning import read
from receipt_field_value import features,scores
from replay_second_defender import OUT as BRANCHES
from study_second_defender import files
from support_role_value import SYSTEM


def gather(path,stage,critic):
    from football_loop import state
    dest=DEST/stage/path.name.replace('match-','seed-')
    if dest.exists():
        return read(dest)
    game=load_match(path)
    rows=game['decisions']
    records=read(BRANCHES/stage/dest.name)['records']
    labels=[]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            obs=env.reset()[0]
            cursor=0
            for r in records:
                t=r['tick']
                for z in rows[cursor:t]:
                    obs=env.step(ids[z['action']])[0][0]
                initial=rows[t]['state']
                assert state(obs,12,game['features'])==initial
                snap=env.get_state()
                cursor=t
                item=dict(seed=r['seed'],tick=t,score=r['score'],tag=r['tag'],chosen=r['chosen'],arms={})
                for k,arm in r['arms'].items():
                    env.set_state(snap)
                    first_after=[0,0]
                    for age,b in enumerate(arm['buttons'],1):
                        obs=env.step(ids[keys[b]])[0][0]
                        if age==50:
                            s=state(obs,12,game['features'])
                            now=s['score']
                            expected=scores(features(s),critic)
                        if age>50 and first_after==[0,0]:
                            first_after=[int(v)-old for v,old in zip(obs['score'],now)]
                    end=state(obs,12,game['features'])
                    assert state_hash(end)==arm['end_hash']
                    item['arms'][k]={j:arm[j] for j in ('gf','ga','secured','deep_opponent')}
                    item['arms'][k].update(after_five=[v-u for v,u in zip(now,r['score'])],
                                          expected=expected,actual_first_after_five=first_after)
                labels.append(item)
                env.set_state(snap)
                obs=env.unwrapped.observation()[0]
        finally:
            env.close()
    save(dest,labels)
    return labels


def mixed_return(arm, initial):
    gf,ga=arm['after_five']
    pgf,pga=arm['expected']
    clean=int(initial[1]==0)
    replayed=(gf-ga-clean*int(ga>0) + pgf-pga*(1+clean*int(ga==0))
              +.25*arm['secured']-.125*arm['deep_opponent'])
    return .75*replayed+.25*paired_return(arm,initial)


def model(rows):
    seeds=sorted({r['seed'] for r in rows})
    np.random.default_rng(8442).shuffle(seeds)
    folds={s:i%5 for i,s in enumerate(seeds)}
    deltas={c:[] for c in (.025,.05,.1)}
    for i in range(5):
        heads=fit([r for r in rows if folds[r['seed']]!=i],mixed_return)
        sample=[r for r in rows if folds[r['seed']]==i]
        for cut,d in deltas.items():
            _,v=score(sample,dict(heads=heads,threshold=cut))
            d.extend(v)
    cv={c:float(by_game(d).mean()) for c,d in deltas.items()}
    selected=max(cv,key=lambda c:(cv[c],c))
    return dict(system=SYSTEM,heads=fit(rows,mixed_return),threshold=selected,cross_validated_gain={str(c):v for c,v in cv.items()})


def wait(path):
    start=monotonic()
    while not path.is_file():
        if monotonic()-start>3600:
            raise TimeoutError(path)
        sleep(3)


def main():
    wait(DEST/'critic.json')
    critic=read(DEST/'critic.json')
    for stage,paths in files().items():
        wait(BRANCHES/(stage+'.json'))
        (DEST/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            rows=[r for part in pool.map(partial(gather,stage=stage,critic=critic),paths) for r in part]
        if stage=='train':
            frozen_json(DEST/'role-model.json',model(rows))
        result=assess(rows,read(DEST/'role-model.json'))
        arms=[a for r in rows for a in r['arms'].values()]
        pred=np.array([a['expected'] for a in arms])
        labels=np.array([a['actual_first_after_five'] for a in arms])
        result['critic_on_branches']=dict(arms=len(arms),observed=labels.mean(0).tolist(),estimate=pred.mean(0).tolist(),
            brier=((pred-labels)**2).mean(0).tolist(),constant_brier=((np.asarray(critic['rates'])-labels)**2).mean(0).tolist())
        frozen_json(DEST/(stage+'.json'),result)
        print(stage,result,flush=True)


if __name__=='__main__':
    main()
