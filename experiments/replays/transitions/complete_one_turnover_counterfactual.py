"""Complete the native continuation wherever two verified games cannot identify a single action's return."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from first_defender_at_loss import menus, reconsider as at_loss
from lead_contact_policy import decide
from match_store import load_match, save
from play_crowded_warning import read
from replay_first_defender_at_loss import outcomes
from sampling_protocol import defense_sampler, policy_id
from test_counterattack_outlet_context import cached_player
from trace_one_turnover_button_to_full_time import MATCHES, OUT as AUDIT, after, arm_scores, folders, summarize
from wide_delivery import reconsider as cross

OUT=AUDIT/'verified-to-the-final-whistle'


def engine(path,group):
    from football_loop import state
    seed=int(path.stem[6:])
    rec=next(r for r in read(AUDIT/(group+'.json')) if r['seed']==seed)
    tick,split=rec['tick'],rec['until']
    assert tick<split<rec['full_length'] and 'full_time' not in rec['arms']['alternative']
    blocks=read(AUDIT/'design.json')['groups'][group]
    index=next(j for j,b in enumerate(blocks,1) if seed in b)
    old,new=folders(group,index)
    h=load_match(old/path.name)
    d=load_match(new/path.name)
    fs=d['features']
    cfg=dict(fs)
    feature=cfg.pop('first_defender_at_loss')
    assert h['features']==cfg and not {'central_carry_cover','hard_game_read','carrier_under_pressure'}.intersection(fs)
    cp=(new/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pid=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pid,text)).fetchone()
        if hit:
            return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(pair):
        return ask(pair[0]['content'],pair[1]['content'])
    hist=d['decisions'][:tick]
    try:
        for i in range(tick,split):
            r=dict(h['decisions'][i])
            hist.append(r)
            if m:=menus(hist,i,r['reply']):
                key=ask(feature['system'],m[0])
                r['first_defender_at_loss']=m[2]
                if i==tick:
                    assert key==rec['selected_button'] and r['reply']==rec['alternative_button']
                else:
                    assert key==r['reply']
        with simulator_slot():
            env,keys,ids=setup(d,path)
            try:
                raw=env.reset()[0]
                for r in hist:
                    raw=env.step(ids[r['action']])[0][0]
                assert state(raw,12,fs)==h['decisions'][split]['state']
                snap=env.get_state()
                live=dict(d,decisions=hist)
                buttons=[]
                chain=sha256()
                arms=rec['arms']
                prefix=after(h,tick,min(tick+80,split))
                arms['selected']=arm_scores(d,tick,len(d['decisions']))
                for i in range(split,len(d['decisions'])):
                    hist.append(dict(frame=i,state=state(raw,12,fs)))
                    original=cross(live,i,decide(live,i,choose),choose)
                    key=at_loss(live,i,original,choose)
                    if i==split:
                        assert original==h['decisions'][i]['reply'] and key!=original
                    buttons.append(key)
                    hist[i].update(reply=key,action=keys[key])
                    obs,_,done,_=env.step(ids[keys[key]])
                    assert bool(done)==(i+1==len(d['decisions']))
                    raw=obs[0]
                    z=state(raw,12,fs)
                    chain.update(bytes.fromhex(state_hash(z)))
                    if i+1<=tick+80:
                        prefix.append(z)
                    if i+1==tick+80:
                        assert len(prefix)==80
                        arms['alternative']['eight_seconds']=dict(score=z['score'],reaction=outcomes(prefix,hist[tick]['state']))
                    if i+1==tick+300:
                        arms['alternative']['thirty_seconds']=dict(score=z['score'])
                arms['alternative']['full_time']=dict(score=z['score'])
                mirror=sha256()
                env.set_state(snap)
                for j,key in enumerate(buttons,1):
                    obs,_,done,_=env.step(ids[keys[key]])
                    assert bool(done)==(j==len(buttons))
                    mirror.update(bytes.fromhex(state_hash(state(obs[0],12,fs))))
                assert mirror.digest()==chain.digest()
                assert arms['alternative']['full_time']['score']==list(map(int,obs[0]['score']))
            finally:
                env.close()
    finally:
        db.close()
    assert set(arms['alternative'])==set(arms['selected'])
    rec.update(branch_buttons=''.join(buttons),verified_suffix=len(buttons),suffix_sha256=chain.hexdigest())
    save(OUT/group/f'seed-{seed}.json',dict(records=[rec]))


def agreement(rows):
    stats={}
    for period in ('eight_second_reward','eight_second_gd','thirty_second_gd'):
        counts=Counter()
        for r in rows:
            if r['tick'] is None:
                continue
            k='thirty_seconds' if period=='thirty_second_gd' else 'eight_seconds'
            if k not in r['arms']['selected']:
                continue
            estimates=[]; finals=[]
            for arm in ('selected','alternative'):
                m=r['arms'][arm]
                a,b=m[k]['score']
                x=a-b
                if period=='eight_second_reward':
                    v=m[k]['reaction']
                    x+=.12*v['stable_regain_by_8s']-.05*v['box_before_regain']
                estimates.append(x)
                a,b=m['full_time']['score'];finals.append(a-b)
            dx=round(estimates[0]-estimates[1],5);dy=finals[0]-finals[1]
            counts['pairs']+=1
            counts['short_horizon_tie']+=dx==0
            counts['full_time_tie']+=dy==0
            if dx!=0 and dy!=0:
                counts['agreed' if dx*dy>0 else 'disagreed']+=1
        stats[period]=counts
    return stats


def main():
    OUT.mkdir(exist_ok=True)
    groups=read(AUDIT/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups=groups,method=(
        'Use every first disagreement between the two verified hard-game prompts. Change just the '
        'button at that decision; current Inkling chooses every subsequent one. Reuse the older '
        'verified trajectory while every later button equals the current policy. When it differs, '
        'rebuild the live game at that frame, run the current policy to full time, and independently '
        'replay every suffix state. Compare observed 8 s reward, 8 s and 30 s goal difference '
        'with full-time goal difference. Track tied and informative pairs separately.')))
    all_rows=[]; results={}
    cache=cached_player(MATCHES/'player')
    try:
        for group,blocks in groups.items():
            while not (AUDIT/(group+'.json')).exists():
                sleep(8)
            records={r['seed']:r for r in read(AUDIT/(group+'.json'))}
            for j,seeds in enumerate(blocks,1):
                old,new=folders(group,j)
                missing=[new/f'match-{s}.json' for s in seeds if records[s]['tick'] is not None
                         and 'full_time' not in records[s]['arms']['alternative']]
                for r in collect(missing,group,cache,OUT,__file__):
                    records[r['seed']]=r
            rows=list(records.values())
            result=summarize(rows)
            assert result['first_disagreements']==result['horizons']['full_time']['identified']
            results[group]=dict(**result,agreement=agreement(rows))
            save(OUT/(group+'-complete.json'),rows)
            all_rows.extend(rows)
            save(OUT/'results.json',results)
            print(group,result['horizons']['full_time'],results[group]['agreement'],flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    results['all']=dict(**summarize(all_rows),agreement=agreement(all_rows))
    save(OUT/'results.json',results)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
