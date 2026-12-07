"""Run the moving-receiver adjustment prospectively through full single-player medium games."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json,shutil,subprocess,sys
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_regain_matches import BASE
from probe_moving_short_target import OUT as PARENT
from follow_named_runner import SYSTEM
from match_store import load_match,save
from actual_pass_results import sample
from measure_offside_possession import fixture,metrics
from audit_referee_offsides import inspect

OUT=PARENT/'full-matches'
SEEDS={'development':list(range(17065,17085)),'confirmation':list(range(17085,17105))}
def prepare():
    OUT.mkdir(exist_ok=True);p=OUT/'player';p.mkdir(exist_ok=True)
    cfg=dict(json.loads((BASE/'features.json').read_text()),follow_named_runner=dict(system=SYSTEM))
    frozen_json(p/'features.json',cfg)
    for f in ('sampler-checkpoint.txt','tactics.txt'):
        if not (p/f).exists():shutil.copyfile(BASE/f,p/f)
        assert (p/f).read_bytes()==(BASE/f).read_bytes()
    frozen_json(OUT/'design.json',dict(seeds=SEEDS,description="Apply the frozen moving-receiver cue at every natural open-play short-pass opportunity. The control is the currently deployed score-aware medium player. Both choose every native action with the same hosted checkpoint. Do not use the exploratory long-pass policy that produced the focal concession. Compare on previously unused medium seeds. Require an actual first divergence at a verified eligible state, strictly fewer actual attacking offsides, no fewer wins or clean wins, no more conceded goals, at least 90% of goals for, and improved pass completion, possession share or length. Repeat on untouched paired medium seeds before official qualification."))
    for stage in ('archive_a','archive_b'):
        z=json.loads((PARENT/(stage+'.json')).read_text())['counts'];a,b=Counter(z['track_shirt']),Counter(z['usual'])
        assert a['changed']>=5 and a['offside']<b['offside'] and a['completed']>=b['completed'] and a['gf']>=b['gf'] and a['ga']<=b['ga']
    return p
def audit_one(args):
    stage,m,seed=args;root=OUT/stage;f=root/'medium'/m/f'match-{seed}.json';rf=root/'referee'/f'medium-{m}-{f.name}'
    g=load_match(f)
    if not rf.exists():
        reused=False;other=root/'medium/usual'/f.name;oldref=root/'referee'/f'medium-usual-{f.name}'
        if m=='track' and oldref.exists() and other.is_file() and not any(r.get('runner_track') for r in g['decisions']):
            b=load_match(other)
            if g['score']==b['score'] and len(g['decisions'])==len(b['decisions']) and all(x['reply']==y['reply'] and x['state']==y['state'] for x,y in zip(g['decisions'],b['decisions'],strict=True)) and g['final_state']==b['final_state']:
                rf.symlink_to(oldref);reused=True
        if not reused:save(rf,inspect(f))
    v=(root,'medium',m,seed);c=sample(v)[2];sp=fixture(v)[3]
    wh={w['decision'] for w in json.loads(rf.read_text())['offsides'] if w['awarded_to']==1};events=[]
    for i,r in enumerate(g['decisions']):
        q=r.get('runner_track')
        if q and q['stage']=='open':
            from pair_lead_pass_decisions import outcome
            result=outcome(g['decisions']+[dict(state=g['final_state'])],i,wh)
            events.append(dict(seed=seed,tick=i,original=q['original'],chosen=r['reply'],geometry=q['window'],first=result))
    return c,sp,events
def audit(stage,m):
    root=OUT/stage;dest=root/(m+'-audit.json')
    if dest.is_file():return
    with ProcessPoolExecutor(max_workers=2) as pool:rs=list(pool.map(audit_one,[(stage,m,s) for s in SEEDS[stage]]))
    c=sum((a for a,_,_ in rs),Counter());pos=sum((b for _,b,_ in rs),Counter());events=[e for _,_,l in rs for e in l]
    save(dest,dict(offsides=c['all_offsides'],attempts=c['pass_requests'],completed=c['reached_teammate'],completion=100*c['reached_teammate']/c['pass_requests'],**metrics(pos),openings=events))
def arm(stage,m,source):
    root=OUT/stage;folder=root/'medium'/m
    if not (folder/'summary.json').exists():play(folder,'medium','usual',SEEDS[stage],'unused_frozen_comparison',None,None,None,source)
    subprocess.run([str(ROOT/'.football/bin/python'),__file__,'audit',stage,m],check=True)
    return dict(score=json.loads((folder/'summary.json').read_text()),passing=json.loads((root/(m+'-audit.json')).read_text()))
def main(stage):
    p=prepare();root=OUT/stage;root.mkdir(exist_ok=True);(root/'referee').mkdir(exist_ok=True)
    if stage=='confirmation':assert json.loads((OUT/'development.json').read_text())['passed']
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(arm,stage,m,src) for m,src in [('usual',BASE),('track',p)]};rs={m:v.result() for m,v in jobs.items()}
    changes=first_changes(root/'medium/usual',root/'medium/track',SEEDS[stage]);a,b=rs['track']['score'],rs['usual']['score'];v,w=rs['track']['passing'],rs['usual']['passing']
    opened={(e['seed'],e['tick']):e for e in v['openings']}
    for x in changes:
        assert (x['seed'],x['tick']) in opened and x['before']==opened[x['seed'],x['tick']]['original']
    passed=bool(changes) and v['offsides']<w['offsides'] and all(a[k]>=b[k] for k in ('wins','clean_wins')) and a['goals_against']<=b['goals_against'] and 10*a['goals_for']>=9*b['goals_for'] and any(v[k]>w[k] for k in ('completion','mean_spell_s','share_pct'))
    save(OUT/(stage+'.json'),dict(passed=passed,first_changes=changes,results=rs));print(stage,passed,len(changes),{m:([v['score'][k] for k in ('wins','clean_wins','goals_for','goals_against')],v['passing']['offsides']) for m,v in rs.items()},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='audit':audit(*sys.argv[2:])
    else:main(sys.argv[1])
