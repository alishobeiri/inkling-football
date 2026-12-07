"""Check who actually receives the opposition's next pass before mentioning a runner in the defense prompt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from defensive_demonstration_context import eligible
from match_store import load_match,save
from measure_first_defender_action_values import FRESH,MATCHES
from opponent_receiver import encode,NO_PASS,probabilities,weights
from play_crowded_warning import read
from qualify_inkling import file_hash
from shot_preparation import metres
from test_unranked_defender_options import OUT as REPLAY

OUT=REPLAY/'which-opponent-might-receive'
HEAD=Path('runs/tinker-imitation/opponent-pass-forecast/model.json')
HORIZON=28


def label(rows,t):
    s=rows[t]['state']
    carrier=s['possession'][1]
    for row in rows[t+1:t+HORIZON+1]:
        z=row['state']
        if z['mode']!='normal' or z['score']!=s['score'] or z['possession'][0]==0:
            break
        if z['possession'][0]==1 and z['possession'][1]!=carrier:
            return z['possession'][1]
    return NO_PASS


def risk(s,model):
    x,mask=encode(s)
    p=probabilities(x,mask,model)
    # An attacker may not be offside in their own half or when behind the ball.
    line=min(0,s['ball'][0],sorted(pt[0] for pt,on in zip(s['ours'],s['ours_active']) if on)[1])
    free=[j for j in range(1,11) if mask[j] and s['theirs'][j][0]>=line]
    if not free:
        return p,None,None
    likely=max(free,key=lambda j:p[j])
    nearest=min(free,key=lambda j:dist(metres(s['ball']),metres(s['theirs'][j])))
    return p,likely,nearest


def collect(job):
    group,folder,seed=job
    dest=OUT/group/f'seed-{seed}.json'
    if dest.exists():
        return read(dest)
    g=load_match(folder/f'match-{seed}.json')
    rows=g['decisions']
    decisions={r['tick'] for r in read(REPLAY/group/f'seed-{seed}.json')['records']}
    ticks=set(decisions)
    previous=-HORIZON
    for t,row in enumerate(rows[:-HORIZON]):
        if t-previous>=HORIZON and t%4==0 and eligible(row['state']):
            ticks.add(t)
            previous=t
    cfg=read(HEAD)
    model=weights(cfg['path'],cfg['sha256'])
    results=[]
    for t in sorted(ticks):
        s=rows[t]['state']
        p,target,nearest=risk(s,model)
        factual=label(rows,t)
        results.append(dict(tick=t,kind='defensive decision' if t in decisions else 'other field observation',
                            target=target,nearest=nearest,truth=factual,no_pass=float(p[NO_PASS]),
                            p_target=float(p[target]) if target is not None else 0.,
                            completed=bool(factual!=NO_PASS)))
    save(dest,results)
    return results


def metrics(rows):
    count=Counter()
    for r in rows:
        count['observations']+=1
        count['different_opponent_received']+=r['completed']
        if r['target'] is None or r['p_target']<.25:
            continue
        correct=r['target']==r['truth']
        count['forecasts_at_least_25pct']+=1
        count['named_player_received']+=correct
        count['nearest_player_received']+=r['nearest']==r['truth']
        count['predicted_probability_sum']+=r['p_target']
        count['squared_error_sum']+=(r['p_target']-float(correct))**2
    return count


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(REPLAY/'design.json')['groups']
    cfg=read(HEAD)
    frozen_json(OUT/'design.json',dict(groups=groups,model=cfg,method=(
        'Check the frozen opponent-pass head with no retraining. The outcome is a different rival taking '
        'possession within 2.8 seconds before a stoppage, a goal or our side regaining. Take the most likely '
        'currently onside outfielder. Report actual receipt, nearest onside teammate baseline and confidence '
        'at a prespecified 25% threshold. Check both the actual archived two-choice defensive positions and '
        'other clean-sheet defensive observations spaced at least 2.8 seconds per fixture. Before naming '
        'an opponent in the two-choice prompt, require >=10 eligible defensive choices on each held forty, '
        'higher accuracy than nearest, >=25% correct and mean forecast within 15 percentage points on each.')))
    report={}
    digest=file_hash(MATCHES/'player/features.json')
    for group,blocks in groups.items():
        (OUT/group).mkdir(exist_ok=True)
        jobs=[]
        for i,b in enumerate(blocks,1):
            d=FRESH/f'block-{i}' if group=='fresh' else MATCHES/f'{group}-{i}'/'challenger'
            assert file_hash(d/'features.json')==digest
            assert sorted(r['seed'] for r in read(d/'verified-decisions.json') if r['verified_decisions']==3001)==b
            jobs.extend((group,d,seed) for seed in b)
        with ProcessPoolExecutor(3) as pool:
            records=[r for items in pool.map(collect,jobs) for r in items]
        report[group]={k:metrics([r for r in records if r['kind']==k]) for k in ('defensive decision','other field observation')}
        c=report[group]['defensive decision']
        n=c['forecasts_at_least_25pct']
        report[group]['passed']=bool(n>=10 and c['named_player_received']>c['nearest_player_received']
                                    and c['named_player_received']>=.25*n
                                    and abs(c['named_player_received']-c['predicted_probability_sum'])<=.15*n)
        save(OUT/'results.json',report)
        print(group,n,c['named_player_received'],c['nearest_player_received'],report[group]['passed'],flush=True)
    save(OUT/'decision.json',dict(test_prompt=all(report[g]['passed'] for g in ('confirmation','fresh'))))


if __name__=='__main__':
    main()
