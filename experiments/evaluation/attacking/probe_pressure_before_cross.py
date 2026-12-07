"""Test the physical effect of a short press before a winger has released the ball."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

from audit_contested_first_touches import sources
from before_the_cross import situation
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from match_store import load_match, save
from measure_first_touch_kick_window import observe
from play_crowded_warning import read
from shot_preparation import metres
from trace_wide_deliveries import OUT as CROSS

OUT = CROSS / 'pressure-before-the-pass'
HORIZON = 50
HOLD = 6


def starts(rows, seed):
    candidates = []
    for t in range(0,len(rows)-HORIZON,3):
        if rows[t]['state']['score'][1]:
            break
        if info := situation(rows[t]['state']):
            candidates.append((t,info))
    Random(seed+165912).shuffle(candidates)
    result = []
    for t, info in candidates:
        if all(abs(t-j)>=HORIZON for j,_ in result):
            result.append((t,info))
            if len(result)==6:
                break
    return sorted(result)


def rollout(env, api, log, rows, tick, arm, info, fs, keys, ids, extra_measures=None, *, horizon=HORIZON):
    from football_loop import state
    assert api.football_audit_open(bytes(log)) == 0
    states = [rows[tick]['state']]
    release_tick = None
    down = {'personal':'c','teammate':'b'}
    up = {'personal':'C','teammate':'B'}
    for j in range(horizon):
        s = states[-1]
        key = rows[tick+j]['reply']
        if arm in down:
            if j == 0:
                key = down[arm]
            elif release_tick is None and (j==HOLD or s['mode']!='normal' or s['possession']!=[1,info['carrier']]):
                key = up[arm]
                release_tick = j
        api.football_audit_step(j)
        obs = env.step(ids[keys[key]])[0][0]
        states.append(state(obs,12,fs))
    api.football_audit_open(None)
    if arm=='usual':
        assert states[-1] == rows[tick+horizon]['state']
    else:
        name = keys[down[arm]]
        assert name in states[1]['sticky'] and release_tick is not None and name not in states[release_tick+1]['sticky']
    score = states[0]['score']
    end = next((j for j,s in enumerate(states[1:],1) if s['mode']!='normal' or s['score']!=score),len(states))
    touches = [list(map(int,l.split()[1:])) for l in log.read_text().splitlines() if l.startswith('T ')]
    first_regain = None
    count = 0
    for j,s in enumerate(states[1:end],1):
        count = count+1 if s['possession'][0] == 0 else 0
        if count == 3:
            first_regain = j
            break
    # Attribute only the original winger's first pass, and only a direct, controlled central reception.
    pass_tick = None
    attempted = delivered = False
    for j, ms, team, shirt, anim, kind in touches:
        if j>=end-1:
            break
        if pass_tick is None:
            if (team,shirt)!=(1,info['carrier']):
                break
            if anim in (4,5,6):
                pass_tick=j
                vel=metres(states[j+1]['ball_direction'])
                attempted=vel[1]*(1 if states[j]['ball'][1]>0 else -1)<-.5
        else:
            p=metres(states[j+1]['ball'])
            delivered=attempted and team==1 and shirt!=info['carrier'] and abs(p[1])+3<info['width'] and p[0]<-24 and abs(p[1])<=18
            break
    shots = any(t[2]==1 and t[4] in (7,8) and t[0]<end-1 for t in touches)
    z=states[min(6,end-1)]
    stop=states[end]['mode'] if end<len(states) else None
    result = dict(delivered=bool(delivered), inward_attempt=bool(attempted), regain=first_regain, shot=shots,
        free_kick_against=stop=='free_kick' and states[end]['possession'][0]==1 if stop else False,
        ga=states[-1]['score'][1]-score[1], gf=states[-1]['score'][0]-score[0],
        mate_to_original_carrier_m=round(dist(metres(z['ours'][info['mate']]),metres(z['theirs'][info['carrier']])),2),
        actor_to_original_carrier_m=round(dist(metres(z['ours'][info['actor']]),metres(z['theirs'][info['carrier']])),2),
        release_tick=release_tick,end=state_hash(states[-1]))
    if extra_measures:
        result.update(extra_measures(states, end, touches))
    return result


def extract(job):
    group,path=job
    dest=OUT/group/path.name
    if dest.exists():
        return read(dest)
    api=observe()
    from football_loop import state
    g=load_match(path)
    fs=dict(g['features'],pressure={})
    rows=g['decisions']
    cases=starts(rows,g['seed'])
    records=[]
    if cases:
        with simulator_slot(), TemporaryDirectory() as tmp:
            env,keys,ids=setup(dict(g,features=fs),path)
            try:
                api.football_audit_reset_pose()
                raw=env.reset()[0]
                cursor=0
                for t,info in cases:
                    for row in rows[cursor:t]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=t
                    assert state(raw,12,fs)==rows[t]['state']
                    snap=env.get_state()
                    arms={}
                    for arm in ('usual','personal','teammate'):
                        env.set_state(snap)
                        arms[arm]=rollout(env,api,Path(tmp)/'touches',rows,t,arm,info,fs,keys,ids)
                    records.append(dict(seed=g['seed'],tick=t,info=info,arms=arms))
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                api.football_audit_open(None)
                api.football_audit_reset_pose()
                env.close()
    save(dest,records)
    return records


def totals(rows,arm):
    return Counter(cases=len(rows), inward_attempts=sum(r['arms'][arm]['inward_attempt'] for r in rows),
        deliveries=sum(r['arms'][arm]['delivered'] for r in rows),opponent_shots=sum(r['arms'][arm]['shot'] for r in rows),
        regains=sum(r['arms'][arm]['regain'] is not None for r in rows),
        goals_against=sum(r['arms'][arm]['ga'] for r in rows),goals_for=sum(r['arms'][arm]['gf'] for r in rows),
        free_kicks_against=sum(r['arms'][arm]['free_kick_against'] for r in rows))


def main():
    historical='--historical' in sys.argv
    if historical:
        from trace_wide_deliveries import groups as archived
        previous=archived()
        groups={k:previous[k] for k in ('train','validation')}
    else:
        groups=sources()
    OUT.mkdir(exist_ok=True)
    design='historical-design.json' if historical else 'design.json'
    frozen_json(OUT/design,dict(groups={g:[p.name for p in ps] for g,ps in groups.items()},
        method='Use up to six visible opportunities per hard game in clean-sheet play, sampled without later outcomes and at least five seconds apart. At each native snapshot replay the existing actions, or substitute personal or teammate pressure on the winger, releasing after six ticks or earlier if the carrier changes. Subsequent buttons come from the same archival trajectory. Check exact baseline end state and native press/release registration. Report central deliveries, opponent shots, sustained regains and goals within five seconds. These diagnostic interventions are not autonomous match results.'))
    summary={}
    for group,paths in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows=[r for batch in pool.map(extract,[(group,p) for p in paths]) for r in batch]
        summary[group]={arm:totals(rows,arm) for arm in ('usual','personal','teammate')}
        save(OUT/('historical-results.json' if historical else 'physical-results.json'),summary)
        print(group,summary[group],flush=True)


if __name__=='__main__':
    main()
