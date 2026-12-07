"""Run matched, independently reacting counterfactuals for both second-defender movements."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import dist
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
from match_store import load_match,save
from passing_targets import held_key
from play_crowded_warning import read
from sampling_protocol import defense_sampler,policy_id
from second_defender import offer,SYSTEM
from shot_preparation import metres
from study_second_defender import OUT as STUDY,files,recovery

OUT=STUDY/'matched-roles'
HORIZON=200


def starts(rows,seed):
    times=[]
    for i in range(1,len(rows)-HORIZON):
        if cue:=offer(rows,i,rows[i]['reply'],{}):times.append((i,*cue))
    Random(seed+992237).shuffle(times);selected=[]
    for entry in times:
        if all(abs(entry[0]-other[0])>=HORIZON for other in selected):selected.append(entry)
        if len(selected)==3:break
    return sorted(selected)


def metrics(states,initial,f):
    first=initial[f['actor']];first_other=initial[f['challenger']];z=states[3];pos=metres(z['ours'][f['actor']]);other=metres(z['ours'][f['challenger']]);goal=states[-1]['score']
    ahead=recovery(states[:50],initial['score'],f)
    return dict(**ahead,gf=goal[0]-initial['score'][0],ga=goal[1]-initial['score'][1],
                active_after=states[0]['active'],heading_after=held_key(states[0]),
                support_toward_ball=round(dist(first,f['target'])-dist(pos,f['target']),3),
                support_toward_cover=round(dist(first,f['cover_point'])-dist(pos,f['cover_point']),3),
                challenger_toward_ball=round(dist(first_other,f['target'])-dist(other,f['target']),3),
                deep_opponent=any(s['mode']=='normal' and s['possession'][0]==1 and s['ball'][0]<-.70 for s in states[:50]))


def engine(path,stage):
    from football_loop import state
    g=load_match(path);seed=g['seed'];rs=g['decisions'];fs=g['features'];cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        key=policy_id(defense_sampler(fs,system,cp),system)
        hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(key,text)).fetchone()
        if hit:return json.loads(hit[0])['key']
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(messages):return ask(messages[0]['content'],messages[1]['content'])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0];cursor=0
                for t,text,tag in starts(rs,seed):
                    for r in rs[cursor:t]:raw=env.step(ids[r['action']])[0][0]
                    initial=rs[t]['state'];assert state(raw,12,fs)==initial;snap=env.get_state();cursor=t
                    chosen=ask(SYSTEM,text);assert chosen in tag['options'];arms={}
                    origin={'score':initial['score'],**{n:metres(initial['ours'][n]) for n in (tag['actor'],tag['challenger'])}}
                    for button in dict.fromkeys([tag['original'],tag['step'],tag['cover']]):
                        env.set_state(snap);obs=env.unwrapped.observation()[0];history=rs[:t];live=dict(g,decisions=history);buttons=[];states=[]
                        for tick in range(t,t+HORIZON):
                            s=state(obs,12,fs)
                            if button==tag['original']:
                                assert s==rs[tick]['state'];k=rs[tick]['reply']
                            else:
                                row=dict(frame=tick,state=s);history.append(row);k=decide(live,tick,choose)
                                if tick==t:assert k==tag['original'];k=button
                                row.update(reply=k,action=keys[k])
                            obs=env.step(ids[keys[k]])[0][0];states.append(state(obs,12,fs));buttons.append(k)
                        end=states[-1]
                        if button==tag['original']:assert end==rs[t+HORIZON]['state']
                        else:
                            env.set_state(snap)
                            for k in buttons:obs=env.step(ids[keys[k]])[0][0]
                            assert state(obs,12,fs)==end
                        arms[button]=dict(**metrics(states,origin,tag),buttons=''.join(buttons),end_hash=state_hash(end))
                    records.append(dict(seed=seed,tick=t,tag=tag,chosen=chosen,score=initial['score'],context=text,arms=arms));env.set_state(snap);raw=env.unwrapped.observation()[0]
            finally:env.close()
    finally:db.close()
    save(OUT/stage/path.name.replace('match-','seed-'),dict(records=records))


def summary(rs):
    result={};fields=('gf','ga','regained','secured','lost_unsettled','by_support','by_challenger','deep_opponent')
    for kind in ('original','step','cover','chosen'):
        vs=[r['arms'][r['chosen'] if kind=='chosen' else r['tag'][kind]] for r in rs]
        result[kind]={k:sum(v[k] for v in vs) for k in fields}
    actual=Counter('step' if r['chosen']==r['tag']['step'] else 'cover' if r['chosen']==r['tag']['cover'] else 'original' for r in rs)
    different=sum(r['chosen']!=r['tag']['original'] for r in rs)
    changes=[r['arms'][r['tag']['step']]['support_toward_ball']-r['arms'][r['tag']['cover']]['support_toward_ball'] for r in rs]
    return dict(fixtures=len(set(r['seed'] for r in rs)),positions=len(rs),changed=different,choices=actual,totals=result,
                step_gains_more_ground=sum(v>.05 for v in changes),cover_gains_more_ground=sum(v<-.05 for v in changes),
                average_step_advantage_m=round(sum(changes)/max(1,len(changes)),3))


def main():
    fs=files();OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(horizon_ticks=HORIZON,sampling='Up to three random non-overlapping 20-second windows in every match, irrespective of score or subsequent contact. The opponent must currently own the ball or have controlled it within 16 ticks with at most three intervening home touches. Replay the original button, step toward the projected ball and protect the direct route to goal from the identical snapshot. All subsequent buttons come from the selected Inkling; record the independently sampled context choice. Check the complete baseline and replay the counterfactual to its end hash.'))
    d=fs['train'][0].parent;cache=DecisionCache(CACHE,'',(d/'sampler-checkpoint.txt').read_text().strip());cfg=read(d/'features.json')['passing_target_comparison']
    for n in ('hard_defense_rl','receipt_outlet'):
        if cp:=cfg.get(n,{}).get('sampler'):
            msg=cfg[n+'_system'];cache.specialists[msg]=DecisionCache(CACHE,msg,cp)
    try:
        for stage,paths in fs.items():
            events=collect(paths,stage,cache,OUT,__file__);s=summary(events);save(OUT/(stage+'.json'),s);print(stage,s,flush=True)
    finally:
        cache.db.close()
        for client in cache.specialists.values():client.db.close()

if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
