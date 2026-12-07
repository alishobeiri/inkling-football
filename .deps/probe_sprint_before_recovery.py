"""Compare leaving sprint held with releasing it on the same heading before a close challenge."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist,hypot
from pathlib import Path
import sys

from audit_pre_receipt_motion import groups
from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from measure_delivery_alternatives import OUT as STUDY
from passing_targets import held_key
from play_crowded_warning import read
import probe_incoming_receiver_policy as reactive
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres

OUT=STUDY/'sprint-before-recovery';SYSTEM=('You control the defender marked @. Our goal is left. Judge whether to keep sprinting into the challenge or ease off while running in the same direction. Win the ball and stay close enough to keep it. Choose one displayed button.'+MENU_SUFFIX)


def offer(rows,i,key,model):
    s=rows[i]['state'];actor=s['active'];side,carrier=s['possession'];heading=held_key(s)
    if (not actor or side!=1 or s['mode']!='normal' or s['ball'][0]>=0 or s['ball'][2]>1.0 or not heading
          or key not in (heading,'5') or 'sprint' not in s['sticky']):return
    pos=metres(s['ours'][actor]);enemy=metres(s['theirs'][carrier]);gap=dist(pos,enemy);v=metres(s['ours_direction'][actor]);ball=metres(s['ball'])
    if not 1.5<=gap<=4.5 or dist(pos,(-54.4,0))>dist(enemy,(-54.4,0)) or dist(pos,ball)>5:return
    closing=sum(d*(b-a) for d,a,b in zip(v,pos,enemy))/gap
    if closing<.20:return
    options=[key,'R'] if (s['steps_left']+actor)%2 else ['R',key]
    labels={key:'continue sprint on the held heading','R':'release sprint while keeping the held heading'}
    text=(f"@ #{actor} is goal-side and {gap:.1f} m from their #{carrier}, moving toward him at {closing*10:.1f} m/s. "
          f"The ball is {dist(pos,ball):.1f} m away. Score {s['score'][0]}-{s['score'][1]}. "+' | '.join(k+'='+labels[k] for k in options))
    return text,dict(original=key,alternative='R',options=options,receiver=carrier,shirt=actor,heading=heading)


def files():
    ps=groups()['random'][20:];return {'first':ps[:20],'repeat':ps[20:40]}


def measure(job):
    stage,path=job;g=load_match(path);rows=g['decisions'];rs=read(OUT/stage/path.name.replace('match-','seed-'))['records'];records=[]
    if not rs:return records
    from football_loop import state
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            obs=env.reset()[0];cursor=0
            for r in rs:
                t=r['tick'];tag=r['tag'];
                for x in rows[cursor:t]:obs=env.step(ids[x['action']])[0][0]
                assert state(obs,12,g['features'])==rows[t]['state'];snap=env.get_state();cursor=t;arms={}
                for name,z in r['arms'].items():
                    env.set_state(snap);states=[]
                    for key in z['buttons']:
                        obs=env.step(ids[keys[key]])[0][0];states.append(state(obs,12,g['features']))
                    assert state_hash(states[-1])==z['end_hash']
                    first=states[0];check=first['active']==tag['shirt'];initial=rows[t]['state'];age=None;secure=False;lost=False;streak=0;held=None
                    for j,s in enumerate(states[:50],1):
                        if s['mode']!='normal' or s['score']!=initial['score']:break
                        side,n=s['possession']
                        if side==0:
                            if age is None:age=j;held=n
                            streak+=1;secure|=streak>=6 or held!=n
                        else:
                            streak=0
                            if age is not None and side==1:
                                lost=True;break
                    arms[name]=dict(first_tick_same_player=check,heading_preserved=check and held_key(first)==tag['heading'],
                        first_tick_sprinting=check and 'sprint' in first['sticky'],first_regain=age,secure=secure,
                        lost_before_secure=lost and not secure,gf=z['gf'],ga=z['ga'])
                records.append(dict(seed=r['seed'],tick=t,tag=tag,chosen=r['chosen'],arms=arms));env.set_state(snap);obs=env.unwrapped.observation()[0]
        finally:env.close()
    return records


def main():
    OUT.mkdir(exist_ok=True);fs=files();frozen_json(OUT/'design.json',dict(system=SYSTEM,fixtures={k:[p.name for p in ps] for k,ps in fs.items()},method='At a goal-side close challenge in our half, require that @ is already running toward the carrier with sprint held and the original button keeps the same heading. Offer maintaining sprint or releasing sprint without changing the heading. On separate 20-game sets replay both native buttons with the original Inkling reacting thereafter for eight seconds. Verify actual sprint and heading on the next tick, separately sample the real hosted choice, and count controlled recoveries lasting six ticks or reaching a second teammate before a new opponent possession. Require better secure recoveries without losing goal difference or extra goals conceded, at least five actual chosen changes on each group to justify full-game evaluation.'))
    d=fs['first'][0].parent;cache=DecisionCache(CACHE,'',(d/'sampler-checkpoint.txt').read_text().strip());cfg=read(d/'features.json')['passing_target_comparison']
    for k in ('hard_defense_rl','receipt_outlet'):
        if cp:=cfg.get(k,{}).get('sampler'):
            sysmsg=cfg[k+'_system'];cache.specialists[sysmsg]=DecisionCache(CACHE,sysmsg,cp)
    try:
        for stage,ps in fs.items():
            rs=collect(ps,stage,cache,OUT,__file__);texts={}
            for p in ps:
                rows=load_match(p)['decisions']
                for r in read(OUT/stage/p.name.replace('match-','seed-'))['records']:
                    z=offer(rows,r['tick'],r['tag']['original'],{});assert z[1]==r['tag'];texts[str((r['seed'],r['tick']))]=z[0]
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(5) as pool:buttons=dict(zip(texts,pool.map(lambda t:cache.choose(t,SYSTEM),texts.values()),strict=True))
            save(OUT/(stage+'-choices.json'),buttons)
            import subprocess
            subprocess.run([str(ROOT/'.football/bin/python'),__file__,'--measure',stage],check=True)
    finally:
        cache.db.close()
        for other in cache.specialists.values():other.db.close()


def audit(stage):
    with ProcessPoolExecutor(3) as pool:rs=[r for batch in pool.map(measure,[(stage,p) for p in files()[stage]]) for r in batch]
    keys=read(OUT/(stage+'-choices.json'));totals={k:Counter() for k in ('current','released','hosted')};counts=Counter()
    for r in rs:
        tag=r['tag'];key=keys[str((r['seed'],r['tick']))];assert key in tag['options'];counts['changes']+=key=='R'
        current=r['arms']['current'];alt=r['arms']['read'];
        if current['first_tick_same_player'] and alt['first_tick_same_player']:
            counts['same_defender_both']+=1;counts['first_tick_transition_verified']+=current['first_tick_sprinting'] and not alt['first_tick_sprinting'] and alt['heading_preserved'] and current['heading_preserved']
        for name,z in [('current',current),('released',alt),('hosted',alt if key=='R' else current)]:
            totals[name].update(regained=z['first_regain'] is not None,secure=z['secure'],lost_before_secure=z['lost_before_secure'],gf=z['gf'],ga=z['ga'])
    a,b=totals['current'],totals['hosted'];passed=bool(counts['changes']>=5 and counts['first_tick_transition_verified']>0 and b['secure']>a['secure'] and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga'])
    save(OUT/(stage+'.json'),dict(windows=len(rs),counts=counts,totals=totals,passed=passed,records=rs));print(stage,len(rs),counts,totals,passed,flush=True)

if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        reactive.HORIZON=80;reactive.engine(Path(sys.argv[2]),sys.argv[3],OUT,SYSTEM,offer,model_path=OUT/'design.json',observe_possession=True,observe_counter=True,before_first_concession=False,intervention_key='R')
    elif sys.argv[1:2]==['--measure']:audit(sys.argv[2])
    else:main()
