"""Verify whom GRF selects when the challenger requests a switch after a deflection."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from passing_targets import held_key
from play_crowded_warning import read
from second_defender import recent_challenge
from shot_preparation import metres
from short_pass_projection import projected
from study_second_defender import OUT as STUDY,files,recovery

OUT=STUDY/'switch-after-deflection'


def forecast(rows,i):
    s=rows[i]['state'];actor=s['active']
    if s['possession'][0]!=-1 or not actor or s['mode']!='normal' or not -.97<s['ball'][0]<0 or s['ball'][2]>1.4:return
    if not recent_challenge(rows,i):return
    ball=metres(s['ball']);v=metres(s['ball_direction']);speed=hypot(*v);me=metres(s['ours'][actor]);gap=dist(me,ball)
    if speed<.22 or gap>6:return
    # Identify the actual challenging player from the last controlled opponent touch.
    for j in range(i-1,max(-1,i-14),-1):
        z=rows[j]['state']
        if z['mode']!='normal' or z['score']!=s['score']:return
        if z['possession'][0]==1:break
    else:return
    contact=metres(z['ball']);last_gap=dist(metres(z['ours'][actor]),contact)
    if last_gap>4.0:return
    horizon=min(7,6.5/speed);landing=(ball[0]+horizon*v[0],ball[1]+horizon*v[1]);own=dist(projected(s,'ours',actor,horizon),landing)
    teammates=[(dist(projected(s,'ours',n,horizon),landing),n) for n,on in enumerate(s['ours_active']) if n not in (0,actor) and on]
    if not teammates:return
    other,n=min(teammates)
    if other>8 or own-other<.75:return
    return dict(actor=actor,target=n,rival=z['possession'][1],age=i-j,distance=round(gap,2),speed=round(speed,2),
                other_gap=round(other,2),own_gap=round(own,2),last_gap=round(last_gap,2),landing=[round(x,2) for x in landing])


def one(job):
    stage,p=job;dest=OUT/stage/p.name
    if dest.exists():return read(dest)
    from football_loop import state
    g=load_match(p);rows=g['decisions'];choices=[]
    for i,r in enumerate(rows[:-50]):
        if i and r['reply']!='w' and (f:=forecast(rows,i)):choices.append((i,f))
    Random(g['seed']+38307).shuffle(choices);selected=[]
    for item in choices:
        if all(abs(item[0]-t)>=50 for t,_ in selected):selected.append(item)
        if len(selected)==6:break
    selected.sort();result=[]
    if selected:
        with simulator_slot():
            env,keys,ids=setup(g,p)
            try:
                obs=env.reset()[0];cursor=0
                for t,f in selected:
                    for r in rows[cursor:t]:obs=env.step(ids[r['action']])[0][0]
                    s=rows[t]['state'];assert state(obs,12,g['features'])==s;snap=env.get_state();cursor=t;arms={}
                    for name in ('current','switch'):
                        env.set_state(snap);states=[]
                        for j in range(50):
                            k='w' if j==0 and name=='switch' else rows[t+j]['reply']
                            obs=env.step(ids[keys[k]])[0][0];states.append(state(obs,12,g['features']))
                        if name=='current':assert states[-1]==rows[t+50]['state']
                        seats=[z['active'] for z in states[:6]];first=states[0];third=states[2];goalward=dist(metres(third['ours'][f['actor']]),metres(s['ours'][f['actor']]))
                        arms[name]=dict(next=seats[0],active=seats,target_in_five=f['target'] in seats[:5],
                                        original_challenger_travel_m=round(goalward,3),
                                        **recovery(states,s['score'],dict(actor=f['target'],challenger=f['actor'])))
                    result.append(dict(seed=g['seed'],tick=t,tag=f,original=rows[t]['reply'],arms=arms));env.set_state(snap);obs=env.unwrapped.observation()[0]
            finally:env.close()
    save(dest,result);return result


def main():
    OUT.mkdir(exist_ok=True);fs=files()
    frozen_json(OUT/'design.json',dict(method='The opponent’s last on-ball touch had the current outfielder within four metres. The ball is now loose and moving, and another outfielder is at least 0.75 metres closer to the projected ball. At up to six separated opportunities per match, verify which player the native switch actually selects on the next tick. Compare to continuing the existing action from an identical saved position. Replay the same subsequent controls for a five-second mechanical check, without treating those outcomes as independently reacting model decisions.'))
    for stage in ('train','validation','confirmation'):
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:rs=[r for batch in pool.map(one,[(stage,p) for p in fs[stage]])for r in batch]
        totals={}
        for a in ('current','switch'):
            c=Counter()
            for r in rs:
                z=r['arms'][a];f=r['tag'];c.update(exact_next=z['next']==f['target'],selected_someone_else=z['next'] not in (f['actor'],f['target']),
                  kept_control=z['next']==f['actor'],by_five=z['target_in_five'],secured=z['secured'],by_support=z['by_support'],
                  moving_after_handoff=z['original_challenger_travel_m']>.10)
            totals[a]=c
        report=dict(positions=len(rs),fixtures=len({r['seed'] for r in rs}),totals=totals);save(OUT/(stage+'.json'),report);print(stage,report,flush=True)

if __name__=='__main__':main()
