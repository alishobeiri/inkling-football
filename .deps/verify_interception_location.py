"""Check whether first-touch passes are kicked and where their opponent actually gets the ball."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from fit_counterattack_exposure import OUT
from match_store import load_match,save
from measure_delivery_alternatives import FUNCTIONS
from pass_delivery_value import routes
from play_crowded_warning import read
from shot_preparation import metres
from test_counterattack_outlet_context import loss_point
from test_first_touch_pass_or_carry import FIXTURES,OUT as PRIOR
from verify_forward_outlet_contacts import contacts


def trace(source):
    dest=OUT/'physical-interceptions'/source.name
    if dest.exists():return read(dest)
    api=observer()
    from football_loop import state
    seed=int(source.stem[5:]);group=source.parent.name.split('-')[-1]
    path=FIXTURES/f'screen-{group}'/'current'/f'match-{seed}.json'
    game=load_match(path);rs=game['decisions'];out=[]
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0];cursor=0
            for record in read(source)['records']:
                t=record['tick'];s=rs[t]['state']
                for row in rs[cursor:t]:raw=env.step(ids[row['action']])[0][0]
                assert state(raw,12,game['features'])==s
                cursor=t;snap=env.get_state()
                for button,arm in {a['buttons'][0]:a for a in record['arms'].values()}.items():
                    if button not in ('p','l'):continue
                    env.set_state(snap);log=Path(tmp)/'contacts'
                    assert api.football_audit_open(bytes(log))==0
                    actual=None;team_received=False;live=50
                    try:
                        for j,k in enumerate(arm['buttons']):
                            api.football_audit_step(j);raw=env.step(ids[keys[k]])[0][0]
                            if j>=live:continue
                            if raw['game_mode']!=0 or list(raw['score'])!=s['score']:
                                live=j;continue
                            if actual is None and not team_received:
                                if raw['ball_owned_team']==1:actual=(int(raw['ball_owned_player']),metres(raw['ball']))
                                elif raw['ball_owned_team']==0 and raw['ball_owned_player']!=s['active']:team_received=True
                        assert state_hash(state(raw,12,game['features']))==arm['end_hash']
                    finally:api.football_audit_open(None)
                    c=contacts(log,s['active'],live,FUNCTIONS[button]);kicked=c['kick'] is not None
                    f=loss_point(s,button,routes(s));origin=metres(s['ball'])
                    target=routes(s).get(button)
                    out.append(dict(seed=seed,tick=t,button=button,kicked=kicked,
                        native_target=c['kick']['target'] if kicked else None,estimated_receiver=target['shirt'] if target else None,
                        first_after_kick=c['after_kick'],opponent_control=actual[0] if actual else None,
                        estimated_interceptor=f['rival'],distance_to_prediction=dist(f['point'],actual[1]) if actual else None,
                        distance_to_origin=dist(origin,actual[1]) if actual else None))
                env.set_state(snap);raw=env.unwrapped.observation()[0]
        finally:env.close()
    save(dest,out)
    return out


def summarize(rs):
    loc=[r for r in rs if r['opponent_control'] is not None]
    return dict(trials=len(rs),native_kicks=sum(r['kicked'] for r in rs),lost_before_teammate=len(loc),
                correct_interceptor=sum(r['opponent_control']==r['estimated_interceptor'] for r in loc),
                projected_error_m=median(r['distance_to_prediction'] for r in loc) if loc else None,
                origin_error_m=median(r['distance_to_origin'] for r in loc) if loc else None)


def main():
    (OUT/'physical-interceptions').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        records=[r for group in pool.map(trace,sorted(PRIOR.glob('group-*/seed-*.json'))) for r in group]
    result={k:summarize(v) for k,v in [('all',records),('kicked',[r for r in records if r['kicked']]),
                                       ('no_kick',[r for r in records if not r['kicked']])]}
    save(OUT/'interception-location-check.json',result)
    print(result,flush=True)


if __name__=='__main__':main()
