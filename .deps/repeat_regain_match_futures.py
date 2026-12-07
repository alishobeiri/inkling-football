"""Repeat a pair from the same visible pitch and history with two fresh gameplay random streams."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

from bootstrap_support_role import wait
from branch_return_run import collect
from build_regain_random_stream import DEST as MODULE
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from finish_regain_pass_or_carry import OUT as STUDY
from lead_contact_policy import decide
from match_store import load_match,save
from play_crowded_warning import read
from sampling_protocol import policy_id,defense_sampler
from score_regain_match_policy import POLICY
from study_second_defender import files
from test_counterattack_outlet_context import cached_player

OUT=STUDY/'repeat-the-same-position'


def stream_api():
    sys.path.insert(0,str(MODULE))
    import _gameplayfootball as native
    assert Path(native.__file__).resolve()==MODULE/'_gameplayfootball.so'
    f=ctypes.CDLL(native.__file__).football_set_replay_stream
    f.argtypes=[ctypes.c_uint];f.restype=ctypes.c_int
    return f


def choose_seeds():
    starts=read(POLICY/'train-openings.json')
    ranked=sorted((r for r in starts if r['tag']),key=lambda r:sha256(f"regain repeated futures {r['seed']}".encode()).digest())
    return [r for flag in (False,True) for r in [s for s in ranked if (s['tag']['original']==s['tag']['passing'])==flag][:6]]


def stream_for(seed,group):
    return int.from_bytes(sha256(f'paired football future {seed} {group}'.encode()).digest()[:4],'little')


def identical_start(env,snap,api,seed,fs,expected):
    from football_loop import state
    env.set_state(snap)
    assert api(seed)==1
    current=env.unwrapped.observation()[0]
    assert state(current,12,fs)==expected
    return current


def probe(path):
    api=stream_api()
    from football_loop import state
    g=load_match(path);rows=g['decisions'];case=next(r for r in choose_seeds() if r['seed']==g['seed'])
    t=case['tick'];fs=g['features']
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for r in rows[:t]:raw=env.step(ids[r['action']])[0][0]
            assert state(raw,12,fs)==rows[t]['state'];snap=env.get_state()
            outcomes=[]
            for mode in ('original','a','b','a','original'):
                env.set_state(snap)
                if mode!='original':identical_start(env,snap,api,stream_for(g['seed'],mode),fs,rows[t]['state'])
                seq=[]
                for j,r in enumerate(rows[t:t+150],t):
                    v=env.step(ids[r['action']])[0][0];s=state(v,12,fs)
                    if mode=='original':assert s==rows[j+1]['state']
                    seq.append(state_hash(s))
                outcomes.append(seq)
            assert outcomes[0]==outcomes[4] and outcomes[1]==outcomes[3] and outcomes[1]!=outcomes[2]
            save(OUT/'rng-check.json',dict(seed=g['seed'],tick=t,original_verified=150,replicated=150,
                  first_distinct_tick=next(i+1 for i,(a,b) in enumerate(zip(outcomes[1],outcomes[2])) if a!=b)))
        finally:env.close()


def engine(path,group):
    api=stream_api()
    from football_loop import state
    g=load_match(path);rs=g['decisions'];fs=g['features'];seed=g['seed']
    case=next(x for x in read(OUT/'design.json')['openings'] if x['seed']==seed)
    t=case['tick'];tag=case['tag'];expected=rs[t]['state'];stream=stream_for(seed,group)
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pol=policy_id(defense_sampler(fs,system,cp),system)
        entry=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pol,text)).fetchone()
        if entry:return json.loads(entry[0])['key']
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def act(msgs):return ask(msgs[0]['content'],msgs[1]['content'])
    arms={}
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for r in rs[:t]:raw=env.step(ids[r['action']])[0][0]
                assert state(raw,12,fs)==expected;snap=env.get_state()
                for role in ('passing','carry'):
                    raw=identical_start(env,snap,api,stream,fs,expected)
                    history=rs[:t];game=dict(g,decisions=history);buttons=[];checks={};short=None
                    for i in range(t,len(rs)):
                        s=state(raw,12,fs);row=dict(frame=i,state=s);history.append(row)
                        k=decide(game,i,act)
                        if i==t:assert k==tag['original'];k=tag[role]
                        if i==t+150:short=s['score']
                        if (i-t)%150==0:checks[i]=state_hash(s)
                        row.update(reply=k,action=keys[k]);buttons.append(k)
                        batch,_,done,_=env.step(ids[keys[k]]);raw=batch[0];assert done==(i==3000)
                    final=state(raw,12,fs)
                    raw=identical_start(env,snap,api,stream,fs,expected)
                    for i,k in enumerate(buttons,t):
                        if i in checks:assert state_hash(state(raw,12,fs))==checks[i]
                        raw=env.step(ids[keys[k]])[0][0]
                    assert state(raw,12,fs)==final
                    arms[role]=dict(score=final['score'],short=short,buttons=''.join(buttons),end_hash=state_hash(final))
            finally:env.close()
    finally:db.close()
    save(OUT/group/path.name.replace('match-','seed-'),dict(records=[dict(seed=seed,stream=stream,tick=t,arms=arms)]))


def main():
    OUT.mkdir(exist_ok=True)
    openings=choose_seeds();assert len(openings)==12
    ps={int(p.stem[6:]):p for p in files()['train']}
    frozen_json(OUT/'design.json',dict(openings=openings,method='Select twelve training positions without reading outcomes, six with an ordinary pass and six with an ordinary carry. Replay both buttons to full time for the original future plus two new independent future gameplay random streams per position, shared between the two buttons in each pair. Keep the original pitch, history, and frozen Inkling policy. Only the research module changes the serialized gameplay generator. Repeat each trajectory to verify its full score. Exclude these matched variants from game win rates.'))
    paths=[ps[r['seed']] for r in openings]
    if not (OUT/'rng-check.json').exists():
        import subprocess
        from qualify_inkling import ROOT
        subprocess.run([str(ROOT/'.football/bin/python'),__file__,'--probe',str(paths[0])],check=True)
    def group(name):
        cache=cached_player(paths[0].parent)
        try:return collect(paths,name,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():c.db.close()
    with ThreadPoolExecutor(2) as pool:list(pool.map(group,('a','b')))
    wait(STUDY/'train.json');cases=[];counts=Counter()
    for r in openings:
        filename=f"seed-{r['seed']}.json";orig,=read(STUDY/'train'/filename)['records']
        t=r['tag'];scores={t['original']:orig['current'],orig['alternate_button']:orig['alternate']}
        pairs=[[scores[t['passing']],scores[t['carry']]]]
        for name in ('a','b'):
            v,=read(OUT/name/filename)['records']
            pairs.append([v['arms'][k]['score'] for k in ('passing','carry')])
        ds=[(x[0]-x[1])-(y[0]-y[1]) for x,y in pairs]
        counts['positions']+=1;counts['changes_sign']+=max(ds)>0 and min(ds)<0
        counts['same_margin_difference_all_three']+=len(set(ds))==1
        counts['original_and_mean_opposite']+=ds[0]*sum(ds)<0
        counts['original_and_new_futures_opposite']+=ds[0]*sum(ds[1:])<0
        counts['all_three_tied']+=not any(ds)
        cases.append(dict(seed=r['seed'],scores_pass_then_carry=pairs,goal_difference_advantages=ds))
    save(OUT/'report.json',dict(summary=counts,cases=cases));print(counts,flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1:2]==['--probe']:probe(Path(sys.argv[2]))
    else:main()
