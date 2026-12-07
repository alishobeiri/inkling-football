"""Estimate the terminal value of changing exactly one pass, then resuming the current player."""
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from lead_contact_policy import decide
from match_analysis import score_totals
from match_store import load_match,save
from measure_delivery_alternatives import OUT as STUDY, fixtures
from pass_delivery_value import offer, SYSTEM
from play_crowded_warning import read
from sampling_protocol import policy_id,defense_sampler

OUT=STUDY/'one-pass-to-full-time'


def engine(path,stage):
    from football_loop import state
    g=load_match(path);rows=g['decisions'];seed=g['seed'];fs=g['features'];model=read(STUDY/'model.json')
    choices=[]
    for t,r in enumerate(rows[:-50]):
        if z:=offer(rows,t,r['reply'],model):choices.append((t,*z))
    dest=OUT/stage/path.name.replace('match-','seed-')
    if not choices:
        save(dest,dict(records=[dict(seed=seed,current=g['score'],alternative=g['score'],opportunities=0)]));return
    t,text,tag=Random(seed+794903).choice(choices)
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        identity=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(identity,text)).fetchone()
        if hit:return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(messages):return ask(messages[0]['content'],messages[1]['content'])
    try:
        chosen=ask(SYSTEM,text);assert chosen in tag['options']
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                obs=env.reset()[0]
                for r in rows[:t]:obs=env.step(ids[r['action']])[0][0]
                assert state(obs,12,fs)==rows[t]['state'];start=env.get_state()
                hist=rows[:t];game=dict(g,decisions=hist);buttons=[];hashes={};bounds=[50,200,600]
                scores={};initial=rows[t]['state']['score']
                for i in range(t,len(rows)):
                    s=state(obs,12,fs);age=i-t
                    if age%200==0:hashes[age]=state_hash(s)
                    if age in bounds:scores[age]=[rows[i]['state']['score'],s['score']]
                    row=dict(frame=i,state=s);hist.append(row);k=decide(game,i,choose)
                    if i==t:assert k==tag['original'];k=tag['alternative']
                    row.update(reply=k,action=keys[k]);buttons.append(k)
                    batch,_,done,_=env.step(ids[keys[k]]);obs=batch[0];assert done==(i==len(rows)-1)
                final=state(obs,12,fs);env.set_state(start);obs=env.unwrapped.observation()[0]
                for age,k in enumerate(buttons):
                    if age in hashes:assert state_hash(state(obs,12,fs))==hashes[age]
                    batch,_,done,_=env.step(ids[keys[k]]);obs=batch[0]
                assert done and state(obs,12,fs)==final
                env.set_state(start)
                for r in rows[t:]:batch,_,done,_=env.step(ids[r['action']]);obs=batch[0]
                assert done and state(obs,12,fs)==g['final_state']
            finally:env.close()
    finally:db.close()
    save(dest,dict(records=[dict(seed=seed,tick=t,opportunities=len(choices),at_start=initial,tag=tag,
                                 context=text,chosen=chosen,current=g['score'],alternative=final['score'],elapsed_scores=scores,
                                 verified_ticks=len(buttons),buttons=''.join(buttons))]))


def main():
    OUT.mkdir(exist_ok=True);groups=fixtures();splits={k:groups[k] for k in ('train','tune','confirm')}
    frozen_json(OUT/'design.json',dict(seeds={k:[p.name for p in ps] for k,ps in splits.items()},method='Sample one eligible pass per fixture uniformly, using only the starting observations. Independently obtain the real hosted choice; simulate both buttons even when the player retains the original. For every subsequent action the same current Inkling reacts to its own live state. Replay both paths to the final whistle. Count games with no opportunities in the policy denominator. Compare goal difference, goals conceded, wins and clean wins. Separate training, tuning and held hard fixtures.'))
    p=groups['train'][0].parent;cache=DecisionCache(CACHE,'',(p/'sampler-checkpoint.txt').read_text().strip())
    cfg=read(p/'features.json')['passing_target_comparison']
    for name in ('hard_defense_rl','receipt_outlet'):
        if cp:=cfg.get(name,{}).get('sampler'):
            system=cfg[name+'_system'];cache.specialists[system]=DecisionCache(CACHE,system,cp)
    try:
        for stage,ps in splits.items():
            rs=collect(ps,stage,cache,OUT,__file__);assert len(rs)==len(ps)
            scores={'current':[],'hosted':[],'always_alternative':[]}
            for r in rs:
                scores['current'].append(r['current']);scores['always_alternative'].append(r['alternative']);scores['hosted'].append(r['alternative'] if r['opportunities'] and r['chosen']==r['tag']['alternative'] else r['current'])
            report=dict(games=len(rs),eligible=sum(bool(r['opportunities']) for r in rs),changed=sum(r.get('chosen')==r.get('tag',{}).get('alternative') for r in rs if r['opportunities']),totals={k:score_totals(v) for k,v in scores.items()})
            frozen_json(OUT/(stage+'.json'),report);print(stage,report,flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()

if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
