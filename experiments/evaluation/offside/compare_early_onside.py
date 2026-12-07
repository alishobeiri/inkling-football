"""Test an earlier ground pass before the available onside run closes on paired medium seeds."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from pathlib import Path
import json,shutil,subprocess,sys
from actual_pass_results import sample
from audit_referee_offsides import inspect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_regain_matches import BASE,SEEDS,OUT as REGAINS
from early_onside_pass import SYSTEM,window
from match_store import load_match,save
from measure_offside_possession import fixture,metrics

OUT=REGAINS.parent/'early-onside-ground-pass'
def prep():
    OUT.mkdir(exist_ok=True)
    d=OUT/'player';d.mkdir(exist_ok=True)
    frozen_json(d/'features.json',dict(json.loads((BASE/'features.json').read_text()),early_onside_pass=dict(system=SYSTEM)))
    for f in ('sampler-checkpoint.txt','tactics.txt'):
        if not (d/f).exists():shutil.copyfile(BASE/f,d/f)
        assert (d/f).read_bytes()==(BASE/f).read_bytes()
    frozen_json(OUT/'design.json',dict(seeds=SEEDS,description="After the incumbent picks a carry, if the current heading offers an open ground pass to a runner who projects at least 0.65 metres onside eight ticks ahead but beyond the line eighteen ticks ahead, let Inkling choose between the early short pass and its original action. Exclude pending kick requests and previous pass reviews. Use the original policy from the next tick, with at most one offer per 1.2 seconds in the same possession.",
        promotion="The first action must change in at least one common state. Compare actual attacking offside calls, average possession length, passing and full-match scores. Require strictly fewer offsides, at least as many wins and clean wins, no more goals against, at least 90% of goals for and improved completion, possession length or possession share; repeat on fresh medium fixtures before submitting a frozen policy for qualification."))
    return d

def setup(stage):
    root=OUT/stage
    base=root/'medium';base.mkdir(parents=True,exist_ok=True)
    target=REGAINS/'full-matches'/stage/'medium/usual'
    if not (base/'usual').is_symlink():(base/'usual').symlink_to(target,target_is_directory=True)
    assert (base/'usual').resolve()==target
    (root/'referee').mkdir(exist_ok=True)
    return root

def audit_one(arg):
    root,arm,seed=arg
    path=root/'medium'/arm/f'match-{seed}.json'
    ref=root/'referee'/f'medium-{arm}-{path.name}'
    if not ref.exists():save(ref,inspect(path))
    a=(root,'medium',arm,seed)
    _,_,passes=sample(a);_,_,_,poss=fixture(a)
    game=load_match(path);rows=game['decisions'];choices=[]
    wh={w['decision'] for w in json.loads(ref.read_text())['offsides'] if w['awarded_to']==1}
    for i,row in enumerate(rows):
        if 'early_reply' not in row:continue
        f=window(rows,i);assert f is not None
        outcome='pending'
        for j in range(i+1,min(len(rows),i+56)):
            s=rows[j]['state'];side,n=s['possession']
            if j-1 in wh:outcome='offside';break
            if s['score']!=row['state']['score'] or s['mode']!='normal':outcome='stoppage';break
            if side==1:outcome='intercepted';break
            if side==0 and n!=row['state']['active']:outcome='named receiver' if n==f['target'] else 'other teammate';break
        choices.append(dict(seed=seed,tick=i,original=row['early_reply'],action=row['reply'],outcome=outcome,**f))
    return passes,poss,choices

def audit(stage,arm):
    root=setup(stage)
    if (root/(arm+'-audit.json')).exists():return
    count=Counter();spells=Counter();cs=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for a,b,c in pool.map(audit_one,[(root,arm,s) for s in SEEDS[stage]]):
            count.update(a);spells.update(b);cs.extend(c)
    result=dict(offsides=count['all_offsides'],passes=count['pass_requests'],completed=count['reached_teammate'],
        completion=100*count['reached_teammate']/count['pass_requests'],**metrics(spells),offers=len(cs),choices=cs)
    save(root/(arm+'-audit.json'),result)
    print(stage,arm,{k:v for k,v in result.items() if k!='choices'},flush=True)

def run_arm(stage,arm,source):
    root=setup(stage);folder=root/'medium'/arm
    if not (folder/'summary.json').exists():
        if arm=='usual':folder=folder.resolve()
        play(folder,'medium','usual',SEEDS[stage],'unused_frozen_comparison',None,None,None,source)
    subprocess.run([str(ROOT/'.football/bin/python'),__file__,'audit',stage,arm],check=True)
    return dict(score=json.loads((folder/'summary.json').read_text()),audit=json.loads((root/(arm+'-audit.json')).read_text()))

def run(stage):
    src=prep();root=setup(stage)
    if stage=='confirmation':assert json.loads((OUT/'development.json').read_text())['passed']
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={arm:pool.submit(run_arm,stage,arm,s) for arm,s in [('usual',BASE),('early',src)]}
        results={arm:f.result() for arm,f in pending.items()}
    diffs=first_changes(root/'medium/usual',root/'medium/early',SEEDS[stage])
    a,b=(results[m] for m in ('early','usual'));p,q=a['audit'],b['audit'];s,t=a['score'],b['score']
    cs={(r['seed'],r['tick']):r for r in p['choices']}
    assert all(cs[(d['seed'],d['tick'])]['original']==d['before'] and d['after']=='p' for d in diffs)
    passed=bool(diffs) and p['offsides']<q['offsides'] and all(s[k]>=t[k] for k in ('wins','clean_wins')) and s['goals_against']<=t['goals_against'] and 10*s['goals_for']>=9*t['goals_for'] and any(p[k]>q[k] for k in ('mean_spell_s','share_pct','completion'))
    save(OUT/(stage+'.json'),dict(passed=passed,first_changes=diffs,results=results))
    print(stage,'qualified for next stage',passed,len(diffs),flush=True)

def verify(stage):
    from verify_pass_review_matches import check
    root=setup(stage)
    with ProcessPoolExecutor(max_workers=2) as pool:v=list(pool.map(check,sorted((root/'medium/early').glob('match-*.json'))))
    assert len(v)==20 and sum(r['verified_decisions'] for r in v)==60020
    save(root/'early-verified.json',v)
if __name__=='__main__':
    if sys.argv[1]=='audit':audit(*sys.argv[2:])
    elif sys.argv[1]=='verify':verify(sys.argv[2])
    else:run(sys.argv[1])
