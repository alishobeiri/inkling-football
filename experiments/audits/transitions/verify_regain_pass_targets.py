"""Inspect native kicks, selected receivers and first touches for the learned outlet pass."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match
from measure_delivery_alternatives import FUNCTIONS
from pass_delivery_value import routes
from passing_targets import held_key
from play_crowded_warning import read
from rank_settled_regain import DEST as RANK
from settled_regain_outlet import offer
from short_pass_projection import UNIT
from study_second_defender import files
from verify_forward_outlet_contacts import contacts

OUT=RANK/'physical-kicks'


def one(path,stage='train'):
    api=observer()
    from football_loop import state
    game=load_match(path)
    rows=game['decisions']
    model=read(RANK/'model.json')
    choices=[]
    for r in read(RANK.parent/stage/path.name):
        t=r['tick']
        cue=offer(rows,t,r['tag']['original'],model)
        if cue and cue[1]['alternative'] in ('p','l'):
            choices.append((r,cue[1]['alternative']))
    records=[]
    if choices:
        with simulator_slot(),TemporaryDirectory() as tmp:
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];cursor=0
                for r,proposal in choices:
                    t=r['tick'];s=rows[t]['state']
                    for q in rows[cursor:t]:raw=env.step(ids[q['action']])[0][0]
                    assert state(raw,12,game['features'])==s
                    geom=routes(s);snap=env.get_state();cursor=t;arms={}
                    for k in (r['tag']['original'],proposal):
                        env.set_state(snap);trace=Path(tmp)/'touches'
                        assert api.football_audit_open(bytes(trace))==0
                        live=50;stopped=None
                        try:
                            for j in range(50):
                                api.football_audit_step(j)
                                key=k if j==0 else rows[t+j]['reply']
                                raw=env.step(ids[keys[key]])[0][0]
                                if live==50 and (raw['game_mode']!=0 or list(raw['score'])!=s['score']):
                                    live=j+1
                                    stopped=int(raw['game_mode'])
                            assert state_hash(state(raw,12,game['features']))==r['results'][k]['end']
                        finally:api.football_audit_open(None)
                        v=contacts(trace,s['active'],live,FUNCTIONS[proposal])
                        shot=v['kick'];first=v['after_kick']
                        arms[k]=dict(kicked=bool(shot),target=shot['target'] if shot else None,
                                     first_team=first['side'] if first else None,first_shirt=first['shirt'] if first else None,
                                     settled_outlet=r['results'][k]['linked'],stoppage=stopped,
                                     kick_time=shot['tick'] if shot else None)
                    records.append(dict(seed=game['seed'],tick=t,ordinary=r['tag']['original'],proposed=proposal,
                                        possible_receiver=geom[proposal]['shirt'],arms=arms))
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
            finally:env.close()
    return records


def main(stage='train'):
    OUT.mkdir(exist_ok=True)
    paths=sorted(files()[stage],key=lambda p:int(p.stem[6:]))[::2]
    with ProcessPoolExecutor(2) as pool:
        records=[r for batch in pool.map(partial(one,stage=stage),paths) for r in batch]
    totals={}
    for mode in ('ordinary','proposed'):
        c=Counter()
        for r in records:
            z=r['arms'][r[mode]]
            c.update(opportunities=1,requested_type_physically_kicked=z['kicked'],
                     first_touch_ours=z['first_team']==0,first_touch_opponent=z['first_team']==1,
                     predicted_target_selected=z['target']==r['possible_receiver'],
                     predicted_shirt_received=z['first_team']==0 and z['first_shirt']==r['possible_receiver'],
                     teammate_in_possession=z['settled_outlet'])
        totals[mode]=c
    frozen_json(OUT/('report.json' if stage=='train' else stage+'.json'),dict(fixtures=len(paths),totals=totals,cases=records))
    print(totals,flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
