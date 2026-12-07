"""Trace the additional goals in paired first-touch replays back to the next turnover."""
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from play_crowded_warning import read
from test_first_touch_pass_or_carry import FIXTURES, OUT
from study_second_defender import OUT as STUDY


def describe(path, r):
    from football_loop import state
    game=load_match(path)
    rows=game['decisions']
    start=rows[r['tick']]['state']
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for row in rows[:r['tick']]:
                raw=env.step(ids[row['action']])[0][0]
            assert state(raw,12,game['features'])==start
            snapshot=env.get_state()
            result={}
            for name,arm in r['arms'].items():
                env.set_state(snapshot)
                opponents=[];goals=[];last_side=0;previous=start['score'];checks={}
                for tick,key in enumerate(arm['buttons'],1):
                    raw=env.step(ids[keys[key]])[0][0]
                    checks[str(tick)]=state_hash(state(raw,12,game['features']))
                    side=int(raw['ball_owned_team'])
                    score=[int(v) for v in raw['score']]
                    if score[1]>previous[1]:
                        goals.append(dict(tick=tick,last_transfer=opponents[-1] if opponents else None))
                    previous=score
                    if raw['game_mode']!=0:
                        last_side=None
                    elif side in (0,1):
                        if side==1 and last_side!=1:
                            x,y=raw['ball'][:2]
                            behind=sum(1 for i,p in enumerate(raw['left_team']) if i and raw['left_team_active'][i] and p[0]<=x)
                            opponents.append(dict(tick=tick,from_home=last_side==0,
                                                  from_goal_line_m=round((float(x)+1)*54.4,1),
                                                  lateral_m=round(float(y)*83.6,1),covering_outfield=behind))
                        last_side=side
                assert state_hash(state(raw,12,game['features']))==arm['end_hash']
                assert len(goals)==arm['ga']
                result[name]=dict(first_transfer=opponents[0] if opponents else None,goals=goals,checks=checks)
        finally:
            env.close()
    return dict(seed=r['seed'],tick=r['tick'],distance_from_goal_line_m=round((start['ball'][0]+1)*54.4,1),
                original=r['tag']['original'],chosen=r['chosen'],run=r['tag']['run'],ground=r['tag']['ground'],arms=result)


def main():
    assert (OUT/'decision.json').is_file()
    result=[]
    for file in sorted(OUT.glob('group-*/seed-*.json')):
        group=int(file.parent.name.split('-')[-1])
        for r in read(file)['records']:
            if r['arms']['read']['ga']>r['arms']['current']['ga']:
                p=FIXTURES/f'screen-{group}'/'current'/f"match-{r['seed']}.json"
                result.append(describe(p,r))
    candidates=[r for r in result if r['chosen']==r['ground'] and r['arms']['read']['goals']]
    if candidates:
        from render_receiver_place_decision import render_pair
        example=min(candidates,key=lambda r:r['arms']['read']['goals'][0]['tick'])
        seed,t=example['seed'],example['tick']
        source=next(OUT.glob(f'group-*/seed-{seed}.json'))
        branch=next(r for r in read(source)['records'] if r['tick']==t)
        p=FIXTURES/f"screen-{source.parent.name.split('-')[-1]}"/'current'/f'match-{seed}.json'
        tracks={k:dict(buttons=a['buttons'],checks=example['arms'][k]['checks']) for k,a in branch['arms'].items()}
        end=example['arms']['read']['goals'][0]['tick']+6
        render_pair(p,dict(seed=seed,tick=t,arms=tracks),('current','read'),
                    ('Current player','First-touch passing prompt'),STUDY/'first-touch-counterattack.mp4',
                    headline='A first-touch choice before a midfield turnover',mark_decision=True,post_ticks=end)
    for r in result:
        for arm in r['arms'].values():del arm['checks']
    save(OUT/'extra-goals.json',dict(cases=result))
    print(len(result),'additional concessions reviewed',flush=True)


if __name__=='__main__':main()
