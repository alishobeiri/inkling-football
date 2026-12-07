"""Follow the first eligible pass in each archived fixture through full time, changing that cue once."""
from collections import Counter
from functools import lru_cache
import json,sqlite3,sys
from pathlib import Path
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from follow_named_runner import SYSTEM,offer
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from probe_moving_short_target import OUT as PARENT,folder,paths
from sampling_protocol import policy_id
from match_analysis import score_totals

OUT=PARENT/'eligible-full-time'
def items(stage):
    rows=json.loads((PARENT/(stage+'.json')).read_text())['events'];first={}
    for r in sorted(rows,key=lambda r:r['event']['tick']):
        first.setdefault(r['event']['seed'],r)
    return first
def underlying(fs):
    if 'protect_lead_pass' in fs:
        from protect_lead_pass import decide
    elif 'release_lane_safety' in fs:
        from release_lane_safety import decide
    elif 'kick_release_aim' in fs:
        from kick_release_aim import decide
    elif 'pass_review' in fs:
        from pass_review import decide
    else:
        from player_context import messages_at
        def decide(g,j,choose):return choose(messages_at(g,j))
    return decide

def engine(p,stage):
    from football_loop import football,state
    g=load_match(p);rs=g['decisions'];seed=g['seed'];case=items(stage)[seed];i=case['event']['tick'];old,new=(case['outcomes'][m] for m in ('usual','track_shirt'))
    assert rs[i]['reply']==old['buttons'][0]
    fs=g['features'];keys=keys_for(*options(fs));actions,ids,_=native_controls(*options(fs));source=underlying(fs)
    out=dict(seed=seed,tick=i,usual=g['score'],original=old['buttons'][0],alternative=new['buttons'][0],first_outcomes=[old['first'],new['first']])
    if old['buttons'][0]==new['buttons'][0]:
        assert new['buttons'][0]!=case['event']['other'] and new['buttons']==old['buttons']
        out.update(track=g['score'],identical_actions=True)
    else:
        cp=(p.parent/'sampler-checkpoint.txt').read_text().strip()
        db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
        @lru_cache(maxsize=8192)
        def ask(s,v):
            h=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(policy_id(cp,s),v)).fetchone()
            if h:return json.loads(h[0])['key']
            print(json.dumps([s,v]),flush=True);return json.loads(input())
        def apply(pair):return ask(pair[0]['content'],pair[1]['content'])
        with simulator_slot():
            en=football.create_environment(env_name=json.loads((p.parent/'settings.json').read_text())['scenario'],representation='raw',other_config_options=dict(action_set=actions,game_engine_random_seed=seed,episode_number=seed%2,render_resolution_x=960,render_resolution_y=540))
            try:
                raw=en.reset()[0]
                for r in rs[:i]:raw=en.step(ids[r['action']])[0][0]
                s=state(raw,12,fs);assert s==rs[i]['state']
                hist=rs[:i].copy();first_score=None;done=False
                for j in range(i,len(rs)):
                    hist.append(dict(frame=j,state=s));view=dict(g,decisions=hist)
                    k=source(view,j,apply)
                    if j<=i+6:
                        z=offer(view,j,k)
                        if z is not None and (j==i or z[1]['stage']=='finish'):
                            line,meta=z;k=ask(SYSTEM,line);hist[-1]['runner_track']=meta
                    if j-i<len(new['buttons']):assert k==new['buttons'][j-i],(seed,j,new['buttons'],k)
                    hist[-1].update(reply=k,action=keys[k]);obs,_,done,_=en.step(ids[keys[k]]);s=state(obs[0],12,fs)
                    if s['score']!=rs[i]['state']['score'] and first_score is None:first_score=(j+1,s['score'])
                    if done:break
                assert done and j==len(rs)-1 and len(hist)==3001
                orig=rs[i]['state']['score']
                expect=[orig[0]+new['gf'],orig[1]+new['ga']]
                assert (first_score[1] if first_score and first_score[0]<=i+130 else orig)==expect
                out.update(track=s['score'],identical_actions=False,first_score=first_score,frames=j+1)
            finally:en.close();db.close()
    save(OUT/stage/p.name.replace('match-','seed-'),dict(records=[out]))
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env');OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method="The movement cue is uncommon. Separately from unconditional full games on new seeds, take the first previously identified eligible cue per archived medium fixture in both frozen outcome-blind cohorts. Give the hosting model that correction once; continue playing the fixture through full time with its own archived context. Require the early actions and first 13-second score outcome to reproduce the prior native branch before counting the terminal result. These games are conditioned on a cue occurring and include older contexts."))
    ss=items(stage);ps=[p for p in paths(stage) if int(p.stem[6:]) in ss]
    cp=(folder('focal')/'sampler-checkpoint.txt').read_text().strip();cache=DecisionCache(CACHE,'',cp)
    try:results=collect(ps,stage,cache,OUT,__file__)
    finally:cache.db.close()
    assert len(results)==len(ps)==len(ss)
    scores={m:score_totals([e[m] for e in results]) for m in ('usual','track')}
    save(OUT/(stage+'.json'),dict(eligible_games=len(results),changed=sum(not r['identical_actions'] for r in results),scores=scores,games=results));print(stage,scores,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--engine':engine(Path(sys.argv[2]),sys.argv[3])
    else:run(sys.argv[1])
