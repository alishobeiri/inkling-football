"""Measure the full-time effect of one actual outlet decision under the same subsequent policy."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sqlite3
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_demonstration_read import reconsider as outlet_read
from lead_contact_policy import decide
from match_store import load_match, save
from play_crowded_warning import read
from player_context import messages_at
from qualify_own_half_outlet_evidence import OUT as PASS
from sampling_protocol import defense_sampler, policy_id
from test_counterattack_outlet_context import cached_player
from wide_delivery import reconsider as cross_read

OUT=PASS/'one-outlet-to-the-final-whistle'


def opening(game):
    rows=game['decisions']
    choices=[i for i,r in enumerate(rows) if (tag:=r.get('hard_game_read')) and tag['original']!=r['reply']]
    if not choices:
        return
    preferred='fresh' if game['seed']%2 else 'pending'
    candidates=[i for i in choices if rows[i]['hard_game_read']['pass_situation']==preferred]
    return Random(310439+game['seed']).choice(candidates or choices)


def engine(path,group):
    from football_loop import state
    game=load_match(path)
    rows,fs=game['decisions'],game['features']
    seed=game['seed']
    dest=OUT/group/path.name.replace('match-','seed-')
    t=opening(game)
    if t is None:
        save(dest,dict(records=[dict(seed=seed,tick=None,accepted=game['score'],usual=game['score'])]))
        return
    assert fs['hard_game_read']['own_half_pass_review'] and 'carrier_under_pressure' not in fs and 'first_defender_at_loss' not in fs
    tag=rows[t]['hard_game_read']
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pid=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pid,text)).fetchone()
        if hit:
            return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):
        return ask(messages[0]['content'],messages[1]['content'])
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0]
                for r in rows[:t]:
                    raw=env.step(ids[r['action']])[0][0]
                assert state(raw,12,fs)==rows[t]['state']
                snap=env.get_state()
                hist=rows[:t]
                live=dict(game,decisions=hist)
                chain=sha256()
                buttons=[]
                horizons={}
                for i in range(t,len(rows)):
                    s=state(raw,12,fs)
                    hist.append(dict(frame=i,state=s))
                    basic=cross_read(live,i,decide(live,i,choose),choose)
                    key=outlet_read(live,i,basic,choose)
                    if i==t:
                        assert basic==tag['original'] and key==rows[t]['reply'] and hist[i]['hard_game_read']==tag
                        key=basic
                    hist[i].update(action=keys[key],reply=key)
                    observations,_,done,_=env.step(ids[keys[key]])
                    assert bool(done)==(i+1==len(rows))
                    raw=observations[0]
                    after=state(raw,12,fs)
                    buttons.append(key)
                    chain.update(bytes.fromhex(state_hash(after)))
                    elapsed=i+1-t
                    if elapsed in (80,300):
                        accepted=rows[i+1]['state'] if i+1<len(rows) else game['final_state']
                        horizons[str(elapsed)]=dict(accepted=accepted['score'],usual=after['score'])
                alternative=after['score']
                mirror=sha256()
                env.set_state(snap)
                for j,key in enumerate(buttons,1):
                    observations,_,done,_=env.step(ids[keys[key]])
                    assert bool(done)==(j==len(buttons))
                    mirror.update(bytes.fromhex(state_hash(state(observations[0],12,fs))))
                assert mirror.digest()==chain.digest()
                assert alternative==list(map(int,observations[0]['score']))
            finally:
                env.close()
    finally:
        db.close()
    rec=dict(seed=seed,tick=t,kind=tag['pass_situation'],original=tag['original'],chosen=rows[t]['reply'],
             observation=messages_at(game,t)[1]['content'],score_at_choice=rows[t]['state']['score'],
             ball=rows[t]['state']['ball'],accepted=game['score'],usual=alternative,horizons=horizons,
             usual_branch_buttons=''.join(buttons),verified_native_states=len(buttons),state_digest=chain.hexdigest())
    save(dest,dict(records=[rec]))


def summary(records):
    totals={}
    for kind in ('all','fresh','pending'):
        subset=[r for r in records if kind=='all' or r.get('kind')==kind]
        result={}
        for horizon in ('80','300','full_time'):
            arms={k:Counter() for k in ('accepted','usual')}
            paired=Counter()
            for r in subset:
                if horizon!='full_time' and horizon not in r.get('horizons',{}):
                    continue
                source=r if horizon=='full_time' else r['horizons'][horizon]
                change={}
                for k,counts in arms.items():
                    a,b=source[k]
                    da,db=(0,0) if horizon=='full_time' else r['score_at_choice']
                    counts.update(fixtures=1,goals_for=a-da,goals_against=b-db)
                    if horizon=='full_time':
                        counts.update(wins=a>b,clean_wins=a>b==0)
                    change[k]=a-b
                d=change['accepted']-change['usual']
                paired['better' if d>0 else 'worse' if d<0 else 'same']+=1
            result[horizon]=dict(arms=arms,goal_difference=paired)
        totals[kind]=result
    return totals


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(PASS/'design.json')
    frozen_json(OUT/'design.json',dict(fixtures={k:plan[k] for k in ('screen','confirmation')},
        method='Select one actual departure from the underlying hosted player per fixture without reading its outcome. '
        'Use a seeded uniform choice, preferring fresh passes on odd seeds and pending requests on even seeds. '
        'Replay from kickoff; at that one identical native state verify both sampled buttons. Compare the archived '
        'accepted button with the underlying hosted button, then use the same outlet-enabled policy on every subsequent '
        'tick. Compare eight-second, thirty-second and terminal returns and clean wins. Replay the entire alternate '
        'action sequence from the saved native state and verify every state. Games without a changed choice have zero '
        'effect and enter only the full-time all-games comparison.'))
    summary_by_group={}
    for group in ('screen','confirmation'):
        if group=='confirmation' and not read(PASS/'screen.json')['passed']:
            break
        cache=cached_player(PASS/'player')
        records=[]
        try:
            for idx,seeds in enumerate(plan[group],1):
                folder=PASS/f'{group}-{idx}'/'challenger'
                wait(folder/'verified-decisions.json')
                assert sorted(r['seed'] for r in read(folder/'verified-decisions.json') if r['verified_decisions']==3001)==seeds
                records.extend(collect([folder/f'match-{s}.json' for s in seeds],group,cache,OUT,__file__))
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        assert len(records)==40
        summary_by_group[group]=summary(records)
        save(OUT/'matched-returns.json',summary_by_group)
        print(group,summary_by_group[group]['all']['full_time'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
