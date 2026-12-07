"""Replay a wide attack with Inkling making the press, release, and all following decisions."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import sqlite3
import sys

from audit_contested_first_touches import PARENT,sources
from bootstrap_support_role import wait
from branch_return_run import collect
from check_winger_pressure_choices import SYSTEM as PLAIN,plain_menu
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from lead_contact_policy import decide
from match_store import load_match,save
from measure_first_touch_kick_window import observe
from phase_controls import keys_for
from play_crowded_warning import read
from probe_pressure_before_cross import HORIZON,OUT
from sampling_protocol import defense_sampler,policy_id
from test_counterattack_outlet_context import cached_player
from wing_press_value import briefing,release_briefing


def engine(path,label):
    group,mode=label.split('-')
    native_cases=read(OUT/group/path.name)
    rng=Random(int(path.stem[6:])+463922)
    cases=sorted(rng.sample(native_cases,min(2,len(native_cases))),key=lambda r:r['tick'])
    dest=OUT/'reactive'/label/path.name.replace('match-','seed-')
    if not cases:
        save(dest,dict(records=[]))
        return
    g=load_match(path);rows=g['decisions'];fs=g['features']
    fs_native=dict(fs,pressure={})
    cfg={}
    if mode=='value':
        cfg=dict(read(OUT/'model.json'),system=(OUT/'coaching/system.txt').read_text())
    cfg_live=dict(fs_native,wide_carrier_pressure=cfg)
    system=cfg.get('system',PLAIN)
    cache=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    checkpoint=(PARENT/'sampler-checkpoint.txt').read_text().strip()
    @lru_cache(maxsize=8192)
    def ask(sys_prompt,text):
        pid=policy_id(defense_sampler(fs,sys_prompt,checkpoint),sys_prompt)
        saved=cache.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pid,text)).fetchone()
        if saved:return json.loads(saved[0])['key']
        print(json.dumps([sys_prompt,text]),flush=True)
        return json.loads(input())
    def choose(pair):return ask(pair[0]['content'],pair[1]['content'])
    api=observe()
    from football_loop import state
    records=[]
    try:
        with simulator_slot(),TemporaryDirectory() as tmp:
            env,keys,ids=setup(dict(g,features=fs_native),path)
            try:
                api.football_audit_reset_pose();raw=env.reset()[0]
                cursor=0
                for case in cases:
                    t=case['tick']
                    for orig in rows[cursor:t]:
                        raw=env.step(ids[orig['action']])[0][0]
                    cursor=t;initial=rows[t]['state']
                    assert state(raw,12,fs_native)==initial
                    snap=env.get_state()
                    history=rows[:t]
                    current=dict(g,decisions=history)
                    live=dict(current,features=cfg_live)
                    log=Path(tmp)/'touches'
                    assert api.football_audit_open(bytes(log))==0
                    buttons=[];hashes=[];press=None;released=None;regain=None;streak=0;live_until=HORIZON+1
                    for j in range(HORIZON):
                        s=state(raw,12,fs_native)
                        row=dict(frame=t+j,state=s);history.append(row)
                        usual=decide(current,t+j,choose)
                        if press is None:
                            assert s==rows[t+j]['state'] and usual==rows[t+j]['reply']
                        key=usual
                        if j==0:
                            if mode=='plain':
                                text=plain_menu(case['info'],t,usual)
                                key=ask(system,text)
                                assert key in (usual,'c','b')
                                tag=dict(phase='start',original=usual,alternative=key,options=[usual,'c','b'])
                            else:
                                update=briefing(live,t,usual)
                                tag=None
                                if update:
                                    text,tag=update;key=ask(system,text)
                                    assert key in tag['options']
                            if tag:row['wide_carrier_pressure']=tag
                            if key!=usual:press=key
                        elif press and released is None and ('pressure' in s['sticky'] or 'team_pressure' in s['sticky']):
                            if update:=release_briefing(history,t+j,usual,keys):
                                text,tag=update
                                key=ask(system,text)
                                assert key in tag['options']
                                row['wide_carrier_pressure']=tag
                                if key==tag['alternative']:released=j
                        row.update(reply=key,action=keys[key]);buttons.append(key)
                        api.football_audit_step(j)
                        raw=env.step(ids[keys[key]])[0][0]
                        after=state(raw,12,fs_native);hashes.append(state_hash(after))
                        if j==0 and press:assert keys[press] in after['sticky']
                        if released==j:assert keys[press] not in after['sticky']
                        if live_until>HORIZON:
                            if after['mode']!='normal' or after['score']!=initial['score']:live_until=j+1
                            else:
                                streak=streak+1 if after['possession'][0]==0 else 0
                                if streak==3 and regain is None:regain=j+1
                    api.football_audit_open(None)
                    if press is None:assert hashes[-1]==case['arms']['usual']['end']
                    touches=[list(map(int,line.split()[1:])) for line in log.read_text().splitlines() if line.startswith('T ')]
                    shot=any(e[2]==1 and e[4] in (7,8) and e[0]<live_until-1 for e in touches)
                    future=after['score']
                    env.set_state(snap)
                    for key,h in zip(buttons,hashes,strict=True):
                        raw=env.step(ids[keys[key]])[0][0]
                        assert state_hash(state(raw,12,fs_native))==h
                    base=case['arms']['usual']
                    records.append(dict(seed=g['seed'],tick=t,pressed=press,released=released,buttons=''.join(buttons),
                        original={k:base[k] for k in ('regain','shot','gf','ga')},
                        candidate=dict(regain=regain,shot=shot,gf=future[0]-initial['score'][0],ga=future[1]-initial['score'][1])))
                    env.set_state(snap)
                    raw=env.unwrapped.observation()[0]
            finally:
                api.football_audit_open(None);api.football_audit_reset_pose();env.close()
    finally:cache.close()
    save(dest,dict(records=records))


def main(mode):
    root=OUT/'reactive';root.mkdir(exist_ok=True)
    if mode=='value':
        wait(OUT/'model.json');wait(OUT/'coaching/system.txt')
    frozen_json(root/(mode+'-design.json'),dict(groups=['confirmation','new'],max_per_fixture=2,mode=mode,
        method='Select up to two neutral, previously sampled opportunities per distinct fixture using a frozen seeded shuffle. Start the intervention once, after which the player chooses every usual or release button on its own evolving state. Verify each resulting state by independent button replay. Score the next five seconds.'))
    cache=cached_player(PARENT)
    results={}
    try:
        gs=sources()
        for group in ('confirmation','new'):
            for p in gs[group]:wait(OUT/group/p.name)
            rows=collect(gs[group],group+'-'+mode,cache,root,__file__)
            totals={}
            for arm in ('original','candidate'):
                vals=[r[arm] for r in rows]
                totals[arm]=dict(positions=len(vals),regains=sum(v['regain'] is not None for v in vals),
                    opponent_shots=sum(v['shot'] for v in vals),gf=sum(v['gf'] for v in vals),ga=sum(v['ga'] for v in vals))
            totals['pressed']=dict(Counter(r['pressed'] or 'ordinary' for r in rows))
            totals['explicit_releases']=sum(r['released'] is not None for r in rows)
            save(root/(group+'-'+mode+'-summary.json'),totals)
            results[group]=totals;print(group,mode,totals,flush=True)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
    save(root/(mode+'-results.json'),results)


if __name__=='__main__':
    if sys.argv[1]=='--engine':engine(Path(sys.argv[2]),sys.argv[3])
    else:main(sys.argv[1])
