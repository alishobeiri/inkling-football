"""Verify the effects of steering a pending short pass back toward its originally intended shirt."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json,sys,sqlite3
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from compare_leading_offsides import OUT as PARENT
from compare_situational_long import OUT as SUPPORT
from evaluate_inkling import DecisionCache,simulator_slot
from follow_named_runner import SYSTEM,line,read
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from passing_targets import held_key,receivers,receiver_on_heading
from onside_passing import margin,POWER
from moving_offside import projection
from sampling_protocol import policy_id

OUT=PARENT/'follow-original-short-receiver'
def folder(stage):
    return SUPPORT/'confirmation/medium/support' if stage=='focal' else PARENT/stage/'medium/score'
def starts(path,stage):
    g=load_match(path);rs=g['decisions'];seen=set();events=[]
    for i,r in enumerate(rs):
        if r['reply'] not in ('1','2','3','4','5','6','7','8','9','r') or i+130>=len(rs):continue
        f=read(rs,i)
        if f is None or f['first'] in seen or r['reply'] not in (f['head'],'5','r'):continue
        seen.add(f['first'])
        if stage=='focal' and i!=2437:continue
        events.append(dict(seed=g['seed'],tick=i,**f))
    return events
def collect_starts(arg):return starts(*arg)
def paths(stage):
    if stage in ('archive_a','archive_b'):
        return [Path(p) for p in json.loads((OUT/'archived-medium-fixtures.json').read_text())[stage]]
    if stage=='focal':return [folder(stage)/'match-17029.json']
    return sorted(folder(stage).glob('match-*.json'))
def plan(stage):
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method="An attacking offside directly preceded a conceded goal in one fresh fixture. The heading stayed fixed through the short-pass animation although the likely shirt changed. Isolate that event for diagnosis. Independently check every first such observable switch per queued short pass in two older, disjoint cohorts of 20 full medium matches. The original likely receiver must remain safely onside and accessible on an adjacent open heading while the new runner lies close to or beyond the line. Compare the original native trajectory with hosted Inkling choosing whether to correct the aim; allow the same short kick to finish for at most 0.6 seconds. Resume the frozen policy for 13 seconds or until a goal. Include successful original kicks. To advance require less offside in both non-focal groups, no fewer completions and no worse scoring or concessions in either, and at least five changed passes in each."))
    path=OUT/(stage+'-positions.json')
    if not path.exists():
        with ProcessPoolExecutor(max_workers=2) as pool:rs=[r for v in pool.map(collect_starts,[(p,stage) for p in paths(stage)]) for r in v]
        if stage=='focal':assert len(rs)==1 and rs[0]['who']==6
        save(path,rs)
    return json.loads(path.read_text())
def engine(path,stage,*,opening=None,follow=None,output=OUT,variant="track_shirt",measure_defense=False,follow_ticks=8):
    if measure_defense:
        from defensive_contact_log import ContactLog
        logger=ContactLog()
    from football_loop import football,state
    from protect_lead_pass import decide as normal
    from situational_long_review import decide as selective
    from player_context import messages_at
    from pass_review import decide as review
    from kick_release_aim import decide as release
    from release_lane_safety import decide as safe_release
    g=load_match(path);rs=g['decisions'];fs=g['features']
    if 'situational_long_review' in fs:choose_base=selective
    elif 'protect_lead_pass' in fs:choose_base=normal
    elif 'release_lane_safety' in fs:choose_base=safe_release
    elif 'kick_release_aim' in fs:choose_base=release
    elif 'pass_review' in fs:choose_base=review
    else:
        def choose_base(game,index,choose):return choose(messages_at(game,index))
    events={r['tick']:r for r in json.loads((output/(stage+'-positions.json')).read_text()) if r['seed']==g['seed']}
    action_set,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True);cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    @lru_cache(maxsize=8192)
    def ask(s,o):
        h=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(policy_id(cp,s),o)).fetchone()
        if h:return json.loads(h[0])['key']
        print(json.dumps([s,o]),flush=True);return json.loads(input())
    def pick(pair):return ask(pair[0]['content'],pair[1]['content'])
    report=[]
    with simulator_slot():
        en=football.create_environment(env_name=json.loads((path.parent/'settings.json').read_text())['scenario'],representation='raw',
            other_config_options=dict(action_set=action_set,game_engine_random_seed=g['seed'],episode_number=g['seed']%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=en.reset()[0];native=en.unwrapped._env._env
            for i in range(max(events)+1):
                if i in events:
                    f=events[i];initial=rs[i]['state'];assert state(raw,12,fs)==initial
                    snap=en.get_state();out={};video={}
                    for arm in ('usual',variant):
                        en.set_state(snap);s=initial;hist=rs[:i].copy();phase=True;first=None;held=0;early=[];continuing=False
                        if measure_defense:
                            active=[s["active"]];regained=None;opponent=None;penalties=0;free_kicks=0;logger.start()
                        if stage=='focal':video[arm]=[]
                        for j in range(i,min(len(rs),i+130)):
                            if arm=='usual':k=rs[j]['reply']
                            else:
                                hist.append(dict(frame=j,state=s));k=choose_base(dict(g,decisions=hist),j,pick)
                                if j==i:
                                    assert k==rs[i]['reply']
                                    if opening is None:
                                        k=ask(SYSTEM,line(f));continuing=k==f['other']
                                    else:
                                        k=opening(hist,j,k,f,ask)
                                elif follow is not None and j<=i+follow_ticks:
                                    k=follow(hist,i,j,k,f,ask)
                                elif continuing and j<=i+6:
                                    if s['possession']!=initial['possession'] or s['active']!=initial['active'] or s['mode']!='normal':continuing=False
                                    else:
                                        aim=f['other'];n=f['who'];pitch=receivers(s,hist[-2]['state'])
                                        if max(margin(s,n),projection(s,n,3))>-.5 or receiver_on_heading(*pitch,aim,POWER['p'])[0]!=n:continuing=False
                                        elif k not in (aim,'5','r') and k in keys:
                                            k=ask(SYSTEM,f"Your short pass to #{n} is still winding up. The runner is onside. {aim}=hold the corrected aim toward #{n} | {k}="+keys[k].replace('_',' '))
                                hist[-1].update(reply=k,action=keys[k])
                            if j<=i+7:early.append(k)
                            if stage=='focal':video[arm].append(dict(frame=j,state=s,action=keys[k]))
                            action=ids[keys[k]];snap0=en.get_state() if phase and first is None else None
                            if measure_defense:logger.step(j)
                            after=state(en.step(action)[0][0],12,fs)
                            if measure_defense:
                                if j<i+8:active.append(after["active"])
                                if after["mode"]!=s["mode"] and after["ball"][0]<0:
                                    if after["mode"]=="penalty":penalties+=1
                                    if after["mode"]=="free_kick":
                                        from math import dist
                                        from tactical_context import xy
                                        b=xy(after["ball"])
                                        gaps=[min(dist(b,xy(p)) for p,on in zip(after[a],after[a+"_active"]) if on) for a in ("ours","theirs")]
                                        free_kicks+=gaps[1]+1/54.4<gaps[0]
                                if after["score"]==initial["score"] and after["mode"]=="normal":
                                    if regained is None and after["possession"][0]==0:regained=j-i+1
                                    if opponent is None and after["possession"][0]==1:opponent=j-i+1
                            if arm=='usual':assert after==(rs[j+1]['state'] if j+1<len(rs) else g['final_state'])
                            if after['score']!=initial['score']:
                                if first is None:first=['goal' if after['score'][0]>initial['score'][0] else 'conceded',j+1,None]
                                s=after;break
                            side,n=after['possession']
                            if phase and after['mode']!='normal':
                                if first is None:
                                    wh=False
                                    if after['mode']=='free_kick':
                                        en.set_state(snap0);native.config.offsides=False
                                        try:wh=int(en.step(action)[0][0]['game_mode'])==0
                                        finally:native.config.offsides=True;en.set_state(snap0)
                                        assert state(en.step(action)[0][0],12,fs)==after
                                    first=['offside' if wh else 'stoppage',j+1,None]
                                phase=False
                            if phase and side==1:
                                phase=False
                                if first is None:first=['opponent',j+1,n]
                            if phase and side==0:
                                held+=1
                                if first is None and n!=initial['active']:first=['completed',j+1,n]
                            s=after
                        out[arm]=dict(first=first or ['unresolved',j+1,None],buttons=early,owned_ticks=held,gf=s['score'][0]-initial['score'][0],ga=s['score'][1]-initial['score'][1])
                        if measure_defense:out[arm].update(active=active,regained=regained,opponent=opponent,
                            shots=logger.shots(),opponent_penalties=penalties,opponent_free_kicks=free_kicks)
                        if stage=='focal':video[arm].append(dict(frame=j+1,state=s))
                    if stage=='focal':
                        save(output/'focal-video-trace.json',dict(source=str(path),start=i,arms=video,outcomes=out))
                    report.append(dict(event=f,outcomes=out));en.set_state(snap)
                raw=en.step(ids[rs[i]['action']])[0][0]
        finally:en.close();db.close()
    save(output/stage/path.name.replace('match-','seed-'),dict(records=report))
def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    es=plan(stage);ps=[p for p in paths(stage) if int(p.stem[6:]) in {e['seed'] for e in es}]
    cp=(folder('focal')/'sampler-checkpoint.txt').read_text().strip()
    assert all((p.parent/'sampler-checkpoint.txt').read_text().strip()==cp for p in ps)
    c=DecisionCache(CACHE,'',cp)
    try:records=collect(ps,stage,c,OUT,__file__) if ps else []
    finally:c.db.close()
    assert len(records)==len(es)
    count={}
    for m in ('usual','track_shirt'):
        z=Counter()
        for r in records:
            o=r['outcomes'][m];u=r['outcomes']['usual'];z[o['first'][0]]+=1;z['changed']+=o['buttons'][0]!=u['buttons'][0];z['named_received']+=o['first'][0]=='completed' and o['first'][2]==r['event']['who']
            for k in ('gf','ga','owned_ticks'):z[k]+=o[k]
        count[m]=z
    save(OUT/(stage+'.json'),dict(positions=len(records),counts=count,events=records));print(stage,len(records),count,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='--engine':engine(Path(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=='scan':
        for stage in ('focal','development','confirmation'):print(stage,len(plan(stage)),flush=True)
    else:run(sys.argv[1])
