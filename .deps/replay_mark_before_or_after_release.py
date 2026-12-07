"""Compare marking a potential receiver before the pass and after the flight confirms him."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from exposed_pass_receiver import HORIZON as PASS_WINDOW, flight_update, menu, warning
from finish_ground_outlet_matches import setup, state_hash
from fit_incoming_receiver import OUT as FLIGHT
from hard_defense_rl import SYSTEM
from lead_contact_policy import decide
from learn_exposed_pass_receiver import DEMO, NEW, OUT as FIT, PASS, spells
from match_store import load_match, save
from phase_controls import prompt_keys
from play_crowded_warning import read
from qualify_coached_delivery import OUT as INCUMBENT
from qualify_inkling import file_hash
from replay_first_defender_at_loss import outcomes
from replay_hard_game_choices import HORIZON
from sampling_protocol import defense_sampler, displayed_keys, policy_id
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider

OUT=FIT/'timing-of-marking'
GROUPS=[('development',DEMO,'screen'),('replication',PASS,'confirmation'),('prospective',NEW,'screen')]
ARMS=('usual','early','flight','both')


def events(game,model,predictor=None):
    rows=game['decisions']
    warned=set()
    for t,spell in enumerate(spells(rows)):
        if t+HORIZON>=len(rows) or rows[t]['state']['score'][1]:
            break
        if t%4 or spell in warned:
            continue
        found=predictor(rows,t) if predictor else warning(rows[t]['state'],model)
        if found:
            warned.add(spell)
            if menu(game,t,rows[t]['reply'],found,0):
                yield t,found


def chosen_events(game,model,predictor=None):
    all_events=list(events(game,model,predictor))
    Random(731044+game['seed']).shuffle(all_events)
    chosen=[]
    for t,info in all_events:
        if all(abs(t-other)>=HORIZON for other,_ in chosen):
            chosen.append((t,info))
        if len(chosen)==2:
            break
    return sorted(chosen)


def engine(path,group,output=OUT,predictor=None):
    from football_loop import state
    g=load_match(path)
    fs=g['features']
    assert file_hash(path.parent/'features.json')==file_hash(INCUMBENT/'player/features.json')
    rows=g['decisions']
    openings=chosen_events(g,read(FIT/'model.json'),predictor)
    dest=output/group/path.name.replace('match-','seed-')
    if not openings:
        save(dest,dict(records=[]))
        return
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    model=read(FLIGHT/'model.json')
    @lru_cache(8192)
    def ask(system,text):
        pid=policy_id(defense_sampler(fs,system,cp),system)
        v=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pid,text)).fetchone()
        if v:
            return json.loads(v[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):
        return ask(messages[0]['content'],messages[1]['content'])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                cursor=0
                for t,alert in openings:
                    for row in rows[cursor:t]:
                        raw=env.step(ids[row['action']])[0][0]
                    cursor=t
                    initial=rows[t]['state']
                    assert state(raw,12,fs)==initial
                    snap=env.get_state()
                    arms={}
                    for arm in ARMS:
                        env.set_state(snap)
                        raw=env.unwrapped.observation()[0]
                        prefix=rows[:t]
                        live=dict(g,decisions=prefix)
                        matches_archive=True
                        armed=arm in ('both','flight')
                        buttons=[]; future=[]; offered=[]
                        for age in range(HORIZON):
                            i=t+age
                            z=state(raw,12,fs)
                            if matches_archive:
                                assert z==rows[i]['state']
                                row=dict(rows[i])
                                prefix.append(row)
                                usual=row['reply']
                            else:
                                row=dict(frame=i,state=z)
                                prefix.append(row)
                                usual=reconsider(live,i,decide(live,i,choose),choose)
                            k=usual
                            now=alert if age==0 and arm in ('early','both') else None
                            if age and armed:
                                if (age>PASS_WINDOW or z['mode']!='normal' or z['score']!=initial['score'] or
                                        z['possession'] not in ([-1,-1],[1,alert['passer']])):
                                    armed=False
                                elif confirm:=flight_update(prefix[-2]['state'],z,alert,model):
                                    now=confirm
                                    armed=False
                            if now and (prompt:=menu(live,i,usual,now,age)):
                                message,tag=prompt
                                assert list(displayed_keys(message,prompt_keys(SYSTEM)))==tag['options']
                                k=ask(SYSTEM,message)
                                assert k in tag['options']
                                offered.append(dict(tick=i,original=usual,picked=k,tag=tag))
                            matches_archive=matches_archive and k==rows[i]['reply']
                            row.update(reply=k,action=keys[k])
                            raw=env.step(ids[keys[k]])[0][0]
                            buttons.append(k)
                            future.append(state(raw,12,fs))
                        if arm=='usual':
                            assert all(z==r['state'] for z,r in zip(future,rows[t+1:t+1+HORIZON],strict=True))
                        env.set_state(snap)
                        for k,z in zip(buttons,future,strict=True):
                            assert state(env.step(ids[keys[k]])[0][0],12,fs)==z
                        arms[arm]=dict(outcomes=outcomes(future,initial),buttons=''.join(buttons),
                                       terminal_hash=state_hash(future[-1]),offers=offered)
                    assert arms['early']['offers'][0]==arms['both']['offers'][0]
                    records.append(dict(seed=g['seed'],tick=t,alert=alert,arms=arms))
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                env.close()
    finally:
        db.close()
    save(dest,dict(records=records))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(groups={k:read(s/'design.json')[stage] for k,s,stage in GROUPS},
        forecast_sha256=file_hash(FIT/'model.json'),flight_sha256=file_hash(FLIGHT/'model.json'),
        method='From each hard fixture sample up to two nonoverlapping potential opposing passes identified '
        'before the kick. Leave regular control, compare one early numerical marking prompt, wait for the '
        'ball flight to confirm the same proposed shirt, or allow both readings. Every prompted action '
        'comes from hosted defensive Inkling. Wait at most 2.8 s with the original passer; cancel after '
        'a turnover or stoppage. Allow the real full player to react to every other state. Independently '
        'rerun each native sequence over eight simulated seconds and report all positions, including '
        'unconfirmed passes and trials in which the button stayed the same.'))
    totals={}
    for group,study,phase in GROUPS:
        cache=cached_player(INCUMBENT/'player')
        results=[]
        try:
            for j,seeds in enumerate(read(study/'design.json')[phase],1):
                folder=study/f'{phase}-{j}'/'current'
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                results.extend(collect([folder/f'match-{s}.json' for s in seeds],group,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        counts={k:Counter() for k in ARMS}
        for r in results:
            for arm,a in r['arms'].items():
                counts[arm].update(a['outcomes'])
                counts[arm]['changed_positions']+=any(m['picked']!=m['original'] for m in a['offers'])
                counts[arm]['offers']+=len(a['offers'])
        totals[group]=dict(positions=len(results),arms=counts)
        save(OUT/'results.json',totals)
        print(group,totals[group],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
