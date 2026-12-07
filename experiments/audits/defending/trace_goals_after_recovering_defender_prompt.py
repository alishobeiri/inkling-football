"""Inspect every Hard development concession and possible defender decisions on its approach."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
from hard_evals import TRIALS, verified_game, read
from match_store import save
from shot_preparation import metres
from unranked_defender_options import menu

TRIAL=TRIALS/'defender-trailing-ball-v1'
OUT=TRIAL/'conceded-goal-review'
TAG='unranked_defender_options'


def trace(job):
    arm,folder,seed=job
    game=verified_game(folder,seed)
    rows=game['decisions']
    entries=[]
    offers=[]
    for t,r in enumerate(rows):
        s=r['state']
        if r.get(TAG):
            offers.append(t)
        z=rows[t+1]['state'] if t+1<len(rows) else game['final_state']
        if z['score'][1]==s['score'][1]:
            continue
        since=max((i for i in range(t) if rows[i]['state']['mode']!='normal' or rows[i]['state']['score']!=s['score']),default=-1)
        last_own=next((i for i in range(t,since,-1) if rows[i]['state']['possession'][0]==0),None)
        last_their=next((i for i in range(t,since,-1) if rows[i]['state']['possession'][0]==1),None)
        count=0;start=since+1
        for i in range(t,since,-1):
            count=count+1 if rows[i]['state']['possession'][0]==0 else 0
            if count==5:
                start=i+5;break
        cooldown=[]
        if arm=='challenger':
            for i in range(max(start,t-80),t+1):
                row=rows[i];q=row['state']
                if i%8 or q['possession'][0]!=1 or q['ours'][q['active']][0]<=q['ball'][0] or row.get(TAG):
                    continue
                last=next((k for k in reversed(offers) if k<i),None)
                if last is None or i-last>=80:
                    continue
                previous=rows[last]['state']
                if hit:=menu(game,i,row['reply']):
                    cooldown.append(dict(tick=i,first=last,old_actor=previous['active'],actor=q['active'],
                        old_carrier=previous['possession'][1],carrier=q['possession'][1],options=hit[1]['options']))
        release=None
        if last_their is not None:
            u=rows[last_their]['state'];b=metres(u['ball'])
            nearest=min((dist(metres(p),b),j) for j,(p,on) in enumerate(zip(u['ours'],u['ours_active'])) if j and on)
            release=dict(tick=last_their,shirt=u['possession'][1],distance=round(dist(b,(-54.4,0)),1),
                width=round(b[1],1),closest_distance=round(nearest[0],1),closest=nearest[1],actor=u['active'])
        entries.append(dict(seed=seed,frame=t,score_before=s['score'],restart=rows[since]['state']['mode'] if since>=0 else None,
            seconds_since_restart=round((t-since)/10,1),seconds_since_stable_own_ball=round((t-start+1)/10,1),
            last_own_tick=last_own,own_half=last_own is not None and rows[last_own]['state']['ball'][0]<0,
            seconds_since_own_touch=None if last_own is None else round((t-last_own)/10,1),
            defensive_offers=[k for k in offers if start<=k<=t],cooldown_opportunities=cooldown,last_opponent_control=release))
    assert len(entries)==game['score'][1]
    return entries


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(TRIAL/'design.json')['screen']
    summary={}
    for arm in ('current','challenger'):
        jobs=[(arm,TRIAL/f'screen-{i}'/arm,s) for i,block in enumerate(groups,1) for s in block]
        with ThreadPoolExecutor(2) as pool:
            goals=[r for block in pool.map(trace,jobs) for r in block]
        first=[g for g in goals if g['score_before'][1]==0]
        result={}
        for label,rows in [('all',goals),('first',first)]:
            result[label]=dict(goals=len(rows),
                restarts_under_8s=Counter(g['restart'] for g in rows if g['seconds_since_restart']<=8),
                own_half_touch_within_8s=sum(g['own_half'] and g['seconds_since_own_touch']<=8 for g in rows),
                own_keeper_in_control_at_last_opponent_touch=sum(bool(g['last_opponent_control'] and g['last_opponent_control']['actor']==0) for g in rows),
                during_prompt_attack=sum(bool(g['defensive_offers']) for g in rows),
                cooldown_menu=sum(bool(g['cooldown_opportunities']) for g in rows),
                cooldown_new_shirt=sum(any(q['actor']!=q['old_actor'] or q['carrier']!=q['old_carrier'] for q in g['cooldown_opportunities']) for g in rows))
        summary[arm]=result
        save(OUT/(arm+'.json'),goals)
        print(arm,result,flush=True)
    save(OUT/'observations.json',summary)


if __name__=='__main__':
    main()
