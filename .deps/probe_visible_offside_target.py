"""Replay every remaining long pass to a clearly offside estimated receiver across the 40 medium games."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sqlite3,json,sys
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from compare_leading_offsides import OUT as PARENT
from evaluate_inkling import DecisionCache,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,keys_for,options
from protect_lead_pass import decide as ordinary
from sampling_protocol import policy_id
from visible_offside_target import decide,SYSTEM

DATA=PARENT/'early-onside-ground-pass/consequence-wording'
OUT=PARENT/'visible-offside-long-receivers'
def records(stage):
    return [r for r in json.loads((DATA/(stage+'-actual-targets.json')).read_text())['events'] if r['key']=='l']
def engine(p,stage):
    from football_loop import state,football
    g=load_match(p);rs=g['decisions'];fs=g['features'];events={a['tick']:a for a in records(stage) if a['seed']==g['seed']}
    opts,indices,_=native_controls(*options(fs));keys=keys_for(*options(fs));cfg=dict(fs,visible_offside_target=dict(system=SYSTEM))
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True);cp=(p.parent/'sampler-checkpoint.txt').read_text().strip()
    @lru_cache(maxsize=2048)
    def ask(s,v):
        hit=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(policy_id(cp,s),v)).fetchone()
        if hit:return json.loads(hit[0])['key']
        print(json.dumps([s,v]),flush=True);return json.loads(input())
    def sample(pair):return ask(pair[0]['content'],pair[1]['content'])
    reports=[]
    with simulator_slot():
        en=football.create_environment(env_name=json.loads((p.parent/'settings.json').read_text())['scenario'],representation='raw',
            other_config_options=dict(action_set=opts,game_engine_random_seed=g['seed'],episode_number=g['seed']%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=en.reset()[0];native=en.unwrapped._env._env
            for i in range(max(events)+1):
                if i in events:
                    orig=rs[i]['state'];snap=en.get_state();assert state(raw,12,fs)==orig
                    effects={}
                    for m in ('usual','review'):
                        en.set_state(snap);hist=rs[:i].copy();s=orig;phase=True;first=None;kept=0;k0=None
                        for j in range(i,min(len(rs),i+130)):
                            if m=='usual':k=rs[j]['reply']
                            else:
                                hist.append(dict(frame=j,state=s))
                                if j==i:
                                    k=decide(dict(g,features=cfg,decisions=hist),j,sample)
                                    assert hist[-1].get('offside_target_reply')=='l' and k!='l'
                                else:k=ordinary(dict(g,decisions=hist),j,sample)
                                hist[-1].update(reply=k,action=keys[k])
                            if j==i:k0=k
                            prior=en.get_state() if phase and first is None else None
                            action=indices[keys[k]];z=state(en.step(action)[0][0],12,fs)
                            if m=='usual':assert z==(rs[j+1]['state'] if j+1<len(rs) else g['final_state'])
                            if z['score']!=orig['score']:
                                if first is None:first='goal' if z['score'][0]>orig['score'][0] else 'conceded'
                                s=z;break
                            side,n=z['possession']
                            if phase and z['mode']!='normal':
                                if first is None:
                                    off=False
                                    if z['mode']=='free_kick':
                                        en.set_state(prior);native.config.offsides=False
                                        try:off=int(en.step(action)[0][0]['game_mode'])==0
                                        finally:native.config.offsides=True;en.set_state(prior)
                                        assert state(en.step(action)[0][0],12,fs)==z
                                    first='offside' if off else 'stoppage'
                                phase=False
                            if phase and side==1:
                                phase=False
                                if first is None:first='intercepted'
                            if phase and side==0:
                                kept+=1
                                if n!=orig['active'] and first is None:first='completed'
                            s=z
                        effects[m]=dict(first=first or 'unresolved',key=k0,controlled=kept,gf=s['score'][0]-orig['score'][0],ga=s['score'][1]-orig['score'][1])
                    expected=events[i]['observed']
                    assert effects['usual']['first']==('completed' if 'teammate' in expected or expected=='named receiver' else expected)
                    reports.append(dict(seed=g['seed'],tick=i,target=events[i]['shirt'],outcomes=effects));en.set_state(snap)
                raw=en.step(indices[rs[i]['action']])[0][0]
        finally:en.close();db.close()
    save(OUT/stage/p.name.replace('match-','seed-'),dict(records=reports))
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env');OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(description="For all residual long ground passes where the likely receiver is at least 0.65 metres beyond the offside line now and at four and eight ticks, offer Inkling a choice of carrying, waiting or moving toward an onside outlet. Branch once at the same native state, followed by the original policy. Count the first outcome, controlled possession ticks and goals in the next 13 seconds. Use all passes, including successful ones. Require fewer whistles, at least as many completions, goal balance and controlled ticks on pooled examples, and no additional concessions in either group before a full-match trial. Both small groups have previously been inspected and any improvement needs fresh testing."))
    src=PARENT/stage/'medium/score';ss={o['seed'] for o in records(stage)};ps=[src/f'match-{s}.json' for s in sorted(ss)]
    cache=DecisionCache(CACHE,'',(src/'sampler-checkpoint.txt').read_text().strip())
    try:rs=collect(ps,stage,cache,OUT,__file__)
    finally:cache.db.close()
    assert len(rs)==len(records(stage));cs={}
    for m in ('usual','review'):
        c=Counter()
        for r in rs:
            e=r['outcomes'][m];c[e['first']]+=1
            for k in ('controlled','gf','ga'):c[k]+=e[k]
        cs[m]=c
    save(OUT/(stage+'.json'),dict(counts=cs,events=rs));print(stage,cs,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--engine':engine(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
