"""Compare the hosted cross defense with usual play from the same native match state."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
import json
import sqlite3
import sys

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from branch_return_run import collect
from collect_contested_touch_directions import PARENT
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from lead_contact_policy import decide
from match_store import load_match,save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from qualify_inkling import file_hash
from sampling_protocol import policy_id,defense_sampler
from test_counterattack_outlet_context import cached_player
from trace_wide_deliveries import OUT
from wide_delivery import SYSTEM,plan,reconsider

RESULTS=OUT/'reactive-cross-replays'
HORIZON=80


def openings(rows,path,cfg):
    cases=[]
    for e in read(OUT/'current'/path.name):
        t=e['tick']
        if t+HORIZON>=len(rows):continue
        if cue:=plan(rows,t,cfg):
            cases.append((t,cue))
    Random(71093+int(path.stem[6:])).shuffle(cases)
    picks=[]
    for t,c in cases:
        if all(abs(t-j)>=HORIZON for j,v in picks):
            picks.append((t,c))
            if len(picks)==2:break
    return sorted(picks)


def engine(path,group):
    cfg=dict(system=SYSTEM,**read(OUT/'forecast.json'))
    api=observe()
    from football_loop import state
    g=load_match(path);fs=g['features'];rows=g['decisions']
    openings_here=openings(rows,path,cfg)
    options=dict(fs,defend_wide_delivery=cfg)
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    cp=(PARENT/'sampler-checkpoint.txt').read_text().strip()
    @lru_cache(maxsize=4096)
    def ask(system,text):
        pid=policy_id(defense_sampler(fs,system,cp),system)
        row=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pid,text)).fetchone()
        if row:return json.loads(row[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):return ask(messages[0]['content'],messages[1]['content'])
    records=[]
    try:
        if openings_here:
            with simulator_slot(),TemporaryDirectory() as tmp:
                log=Path(tmp)/'contacts'
                env,keys,ids=setup(g,path)
                try:
                    api.football_audit_reset_pose();raw=env.reset()[0];cursor=0
                    for t,pred in openings_here:
                        for r in rows[cursor:t]:raw=env.step(ids[r['action']])[0][0]
                        cursor=t;initial=rows[t]['state'];assert state(raw,12,fs)==initial
                        snap=env.get_state();arms={}
                        for arm in ('usual','read'):
                            env.set_state(snap);raw=env.unwrapped.observation()[0]
                            history=rows[:t];live=dict(g,features=options,decisions=history)
                            current=dict(g,decisions=history)
                            assert api.football_audit_open(bytes(log))==0
                            buttons=[];regain=None;streak=0;in_attack=True;changes=[];effects=[]
                            for j in range(HORIZON):
                                i=t+j;s=state(raw,12,fs)
                                row=dict(state=s,frame=i);history.append(row)
                                if arm=='usual':
                                    assert s==rows[i]['state'];key=rows[i]['reply']
                                else:
                                    key=decide(current,i,choose)
                                    if not changes:
                                        assert s==rows[i]['state'] and key==rows[i]['reply']
                                    if j==0 or (j<29 and in_attack and row['state']['possession'][0]!=0):
                                        # Isolate this release. Do not intervene on a second, unrelated delivery.
                                        if j==0:
                                            key=reconsider(live,i,key,choose)
                                            assert row.get('cross_forecast')==pred
                                        else:
                                            from wide_delivery import context
                                            from phase_controls import options as controls
                                            from outlet_pass_intent import pair
                                            if cue:=context(history,i,key,controls(fs)[1]):
                                                text,tag=cue;row['defend_wide_delivery']=tag
                                                key=choose(pair(SYSTEM,text))
                                    if tag:=row.get('defend_wide_delivery'):
                                        if key!=tag['original']:changes.append([j,tag['original'],key])
                                row.update(reply=key,action=keys[key]);buttons.append(key)
                                api.football_audit_step(j);raw=env.step(ids[keys[key]])[0][0]
                                effects.append(state_hash(state(raw,12,fs)))
                                if in_attack and raw['game_mode']==0 and list(raw['score'])==initial['score']:
                                    streak=streak+1 if raw['ball_owned_team']==0 else 0
                                    if streak==3:regain=j+1;in_attack=False
                                else:in_attack=False
                            api.football_audit_open(None)
                            future=state(raw,12,fs)
                            if arm=='usual':assert future==rows[t+HORIZON]['state']
                            touches=[list(map(int,l.split()[1:])) for l in log.read_text().splitlines() if l.startswith('T ')]
                            first=touches[0] if touches else None
                            env.set_state(snap)
                            for j,k in enumerate(buttons):
                                raw=env.step(ids[keys[k]])[0][0]
                                assert state_hash(state(raw,12,fs))==effects[j]
                            arms[arm]=dict(buttons=''.join(buttons),changes=changes,end=effects[-1],
                                first=first[2:5] if first else None,first_tick=first[0]+1 if first else None,
                                first_regain=regain,opponent_shot=any(e[2]==1 and e[4]==8 for e in touches),
                                gf=future['score'][0]-initial['score'][0],ga=future['score'][1]-initial['score'][1])
                        records.append(dict(seed=g['seed'],tick=t,prediction=pred,arms=arms))
                        env.set_state(snap);raw=env.unwrapped.observation()[0]
                finally:api.football_audit_open(None);api.football_audit_reset_pose();env.close()
    finally:db.close()
    save(RESULTS/group/path.name.replace('match-','seed-'),dict(records=records))


def main():
    wait(OUT/'forecast-performance.json')
    RESULTS.mkdir(exist_ok=True)
    paths=sources()
    frozen_json(RESULTS/'design.json',dict(parent=file_hash(PARENT/'features.json'),forecast=read(OUT/'forecast.json'),
        method='Select up to two qualifying crosses per verified match from the 120 current-player fixtures using a seeded shuffle and eight-second separation, without inspecting subsequent touches or scores. Replay ordinary and hosted cross-defense prompts from the same native snapshot. After the initial cross passes, Inkling makes every subsequent choice using the ordinary player. Confirm every state by replaying recorded buttons. Measure physical first touch, shots, stable regain time, and goals over eight seconds. The new full-match qualification stays independent.'))
    cache=cached_player(PARENT);results=[]
    try:
        for name,ps in paths.items():
            rows=collect(ps,name,cache,RESULTS,__file__);results.extend(rows)
            print(name,'paired deliveries',len(rows),flush=True)
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():specialist.db.close()
    totals={}
    for arm in ('usual','read'):
        data=[r['arms'][arm] for r in results]
        regains=[a['first_regain']/10 for a in data if a['first_regain'] is not None]
        totals[arm]=dict(positions=len(data),own_first=sum(bool(a['first'] and a['first'][0]==0) for a in data),
            stable_regains=len(regains),median_regain_s_among_regains=median(regains) if regains else None,
            opponent_shots=sum(a['opponent_shot'] for a in data),gf=sum(a['gf'] for a in data),ga=sum(a['ga'] for a in data))
    counts=Counter(changes=sum(bool(r['arms']['read']['changes']) for r in results),
        goals_prevented=sum(r['arms']['read']['ga']<r['arms']['usual']['ga'] for r in results),
        additional_goals_against=sum(r['arms']['read']['ga']>r['arms']['usual']['ga'] for r in results))
    save(RESULTS/'outcomes.json',dict(totals=totals,paired=counts));print(totals,counts,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
