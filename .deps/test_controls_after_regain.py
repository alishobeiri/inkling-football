"""Try all distinct on-ball control types after the outfielder has already held a regain for half a second."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import dist,hypot
from random import Random
from time import monotonic
import sys

from action_availability import inactive_buttons
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from play_crowded_warning import read
from player_context import ACTION_KEYS
from settled_regain_outlet import opening
from study_second_defender import OUT as BASE,files

OUT=BASE/'after-winning-the-tackle'
HORIZON=50


def probe(path,stage):
    from football_loop import state
    dest=OUT/stage/path.name
    if dest.exists():return read(dest)
    g=load_match(path);rs=g['decisions'];offers=[(i,f) for i in range(6,len(rs)-HORIZON) if (f:=opening(rs,i,rs[i]['reply']))]
    Random(77439+g['seed']).shuffle(offers);starts=[]
    for x in offers:
        if all(abs(t-x[0])>=50 for t,_ in starts):starts.append(x)
        if len(starts)>=4:break
    events=[]
    if starts:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];cursor=0
                for t,tag in sorted(starts):
                    for r in rs[cursor:t]:raw=env.step(ids[r['action']])[0][0]
                    s=rs[t]['state'];assert state(raw,12,g['features'])==s
                    snap=env.get_state();cursor=t;results={}
                    legal=[k for k in ACTION_KEYS if k!='t' and k not in inactive_buttons(s)]
                    if tag['original'] not in legal:legal.append(tag['original'])
                    for k in legal:
                        env.set_state(snap)
                        lost=False;linked=False;home_ticks=0;next_hash=None;return_x=None
                        for j in range(HORIZON):
                            control=k if j==0 else rs[t+j]['reply']
                            raw=env.step(ids[keys[control]])[0][0]
                            if j==0:next_hash=state_hash(state(raw,12,g['features']))
                            if (not lost and raw['game_mode']==0 and list(raw['score'])==s['score']):
                                side=int(raw['ball_owned_team'])
                                if side==1:
                                    lost=True
                                elif side==0:
                                    home_ticks+=1
                                    if int(raw['ball_owned_player'])!=tag['shirt']:
                                        linked=True
                                    return_x=float(raw['ball'][0])
                            elif raw['game_mode']!=0 or list(raw['score'])!=s['score']:
                                break
                        else:j=HORIZON-1
                        # Advance through the first dead ball as well, to compare complete same-input continuations.
                        for q in range(j+1,HORIZON):raw=env.step(ids[keys[rs[t+q]['reply']]])[0][0]
                        final=state(raw,12,g['features'])
                        if k==tag['original']:assert final==rs[t+HORIZON]['state']
                        results[k]=dict(next=next_hash,end=state_hash(final),lost=lost,linked=linked,home_ticks=home_ticks,
                                        advanced=return_x is not None and (return_x-s['ball'][0])*54.4>=8,
                                        gf=final['score'][0]-s['score'][0],ga=final['score'][1]-s['score'][1])
                    events.append(dict(seed=g['seed'],tick=t,tag=tag,results=results))
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
            finally:env.close()
    save(dest,events);return events


def summarize(rows):
    c=Counter()
    by_button={}
    for r in rows:
        arms=r['results'];origin=arms[r['tag']['original']]
        c.update(positions=1,incumbent_lost=origin['lost'],incumbent_linked=origin['linked'],
                 some_nonloss=any(not a['lost'] for a in arms.values()),some_link=any(a['linked'] for a in arms.values()),
                 all_lost=all(a['lost'] for a in arms.values()),all_same_next=len({a['next'] for a in arms.values()})==1,
                 all_same_end=len({a['end'] for a in arms.values()})==1,
                 same_loss_all=all(a['lost']==origin['lost'] for a in arms.values()),
                 alternatives_rescued=origin['lost'] and any(not a['lost'] for a in arms.values()))
        for k,a in arms.items():
            q=by_button.setdefault(k,Counter())
            q.update(trials=1,lost=a['lost'],linked=a['linked'],advanced=a['advanced'],gf=a['gf'],ga=a['ga'])
    return dict(counts=c,buttons=by_button)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(ticks=50,method='At the fifth consecutive controlled touch of a regained ball in our half, with an opponent within four metres, choose up to four random, separated occasions per fixture. Fork every ordinary on-ball button type, including all eight directions and pass types. Replay identical subsequent controls for five seconds, including the full restart. Verify the logged arm. Record the next observed state and the five-second end, whether the opponent won possession before the next stoppage, and whether another teammate got the ball before the loss. This is an action-availability and physical-potential test, with hindsight best cases kept separate from achievable policies.'))
    for stage,paths in files().items():
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            rs=[r for seq in pool.map(partial(probe,stage=stage),paths) for r in seq]
        report=summarize(rs);report['fixtures']=len(paths)
        save(OUT/(stage+'.json'),report)
        print(stage,report['counts'],flush=True)


if __name__=='__main__':
    main()
