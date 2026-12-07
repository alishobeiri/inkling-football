"""Compare how the intended runner actually moves under the CPU and after the handoff."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import dist
from statistics import mean
import sys

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match
from play_crowded_warning import read
from replay_switched_defender import OUT
from shot_preparation import metres
from study_second_defender import files


def run(path,stage):
    from football_loop import state
    game=load_match(path)
    rows=game['decisions']
    samples=read(OUT/stage/path.name.replace('match-','seed-'))['records']
    cases=[]
    if not samples:
        return cases
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            cursor=0
            for record in samples:
                tick=record['tick']
                for row in rows[cursor:tick]:
                    raw=env.step(ids[row['action']])[0][0]
                initial=rows[tick]['state']
                assert state(raw,12,game['features'])==initial
                snap=env.get_state()
                cursor=tick
                shirt=record['tag']['target']
                point=record['tag']['landing']
                opening=metres(initial['ours'][shirt])
                baseline=dist(opening,point)
                arms={}
                for name,data in record['arms'].items():
                    env.set_state(snap)
                    states=[]
                    for k in data['buttons'][:6]:
                        raw=env.step(ids[keys[k]])[0][0]
                        states.append(state(raw,12,game['features']))
                    assert states[0]['active']==data['active_after']
                    if name=='ordinary':
                        assert states==[r['state'] for r in rows[tick+1:tick+7]]
                    end=metres(states[-1]['ours'][shirt])
                    arms[name]=dict(toward_projected=baseline-dist(end,point),
                                    travel=dist(opening,end),ball_gap=dist(end,metres(states[-1]['ball'])),
                                    next_key=data['buttons'][1],sticky=states[0]['sticky'],
                                    secured=data['secured'],support=data['by_support'])
                cases.append(dict(seed=game['seed'],tick=tick,exact=record['arms']['switch']['active_after']==shirt,
                                  still_loose=states[0]['possession'][0]==-1,arms=arms))
                env.set_state(snap)
                raw=env.unwrapped.observation()[0]
        finally:
            env.close()
    return cases


def main(stage):
    with ProcessPoolExecutor(2) as pool:
        cases=[c for part in pool.map(partial(run,stage=stage),files()[stage]) for c in part]
    summary={}
    for label,rows in [('all',cases),('intended_shirt',[r for r in cases if r['exact']]),
                       ('another_shirt',[r for r in cases if not r['exact']])]:
        if not rows:
            continue
        summary[label]={}
        for name in ('ordinary','switch','switch_then_read'):
            arms=[r['arms'][name] for r in rows]
            summary[label][name]=dict(n=len(arms),
                        mean_progress_to_projected_m=round(mean(a['toward_projected'] for a in arms),3),
                        mean_gap_to_actual_ball_m=round(mean(a['ball_gap'] for a in arms),3),
                        moving=sum(a['travel']>.1 for a in arms),secured=sum(a['secured'] for a in arms),
                        next_buttons=Counter(a['next_key'] for a in arms))
    frozen_json(OUT/(stage+'-movement.json'),dict(cases=cases,summary=summary))
    print(stage,{n:{a:[q['mean_progress_to_projected_m'],q['mean_gap_to_actual_ball_m'],q['secured']] for a,q in arms.items()} for n,arms in summary.items()},flush=True)


if __name__=='__main__':
    main(sys.argv[1])
