"""Evaluate earlier offside warnings for long deliveries when protecting a lead."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from collections import Counter
from math import log
import json,shutil,sys,subprocess
from actual_pass_results import sample
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import play,ROOT
from compare_early_onside import OUT as EARLY
from compare_hard_archives import first_changes
from compare_regain_matches import BASE,SEEDS,OUT as REGAIN
from match_store import load_match,save
from measure_offside_possession import fixture,metrics
from audit_referee_offsides import inspect
from protect_lead_pass import protecting

OUT=EARLY.parent/'long-passes-while-leading'
def setup(stage):
    root=OUT/stage;d=root/'medium';d.mkdir(exist_ok=True,parents=True)
    target=REGAIN/'full-matches'/stage/'medium/usual'
    if not (d/'usual').is_symlink():(d/'usual').symlink_to(target,target_is_directory=True)
    (root/'referee').mkdir(exist_ok=True)
    return root
def config():
    fs=json.loads((BASE/'features.json').read_text())
    assert fs['protect_lead_pass']['mode']=='score'
    p=OUT/'player';p.mkdir(exist_ok=True)
    frozen_json(p/'features.json',dict(fs,lead_long_review=dict(long_cut=fs['protect_lead_pass']['short_cut'])))
    for f in ('tactics.txt','sampler-checkpoint.txt'):
        if not (p/f).exists():shutil.copyfile(BASE/f,p/f)
        assert (p/f).read_bytes()==(BASE/f).read_bytes()
    frozen_json(OUT/'design.json',dict(seeds=SEEDS,description="Keep the current score-aware short-pass review. Only while protecting a lead, use its same 10 percent risk cutoff for proposed long ground balls and lofts. Inkling chooses an onside outlet or a carry, and may finish the support route through contact. Compare with the same incumbent on identical medium seeds. Accept on strictly fewer actual attacking offsides with equal or more wins and clean wins, equal or fewer concessions, at least 90% of the goals scored, an actual decision change, and longer possession, higher possession share or better passing. Replicate on the next 20 fresh paired seeds before qualification."))
    return p
def audit_one(args):
    stage,arm,seed=args;root=OUT/stage;p=root/'medium'/arm/f'match-{seed}.json'
    ref=root/'referee'/f'medium-{arm}-{p.name}'
    cached=EARLY/stage/'referee'/ref.name
    if not ref.exists():
        if arm=='usual' and cached.exists():ref.symlink_to(cached)
        else:save(ref,inspect(p))
    arg=root,'medium',arm,seed;_,_,c=sample(arg);_,_,_,sp=fixture(arg)
    return c,sp
def audit(stage,arm):
    root=OUT/stage;p=root/(arm+'-audit.json')
    if p.exists():return
    passes=Counter();pos=Counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for c,sp in pool.map(audit_one,[(stage,arm,s) for s in SEEDS[stage]]):passes.update(c);pos.update(sp)
    save(p,dict(offsides=passes['all_offsides'],completed=passes['reached_teammate'],attempts=passes['pass_requests'],
                completion=100*passes['reached_teammate']/passes['pass_requests'],**metrics(pos)))
def one(stage,arm,source):
    root=OUT/stage;folder=(root/'medium'/arm).resolve()
    if not (folder/'summary.json').exists():
        play(folder,'medium','usual',SEEDS[stage],'unused_frozen_comparison',None,None,None,source)
    subprocess.run([str(ROOT/'.football/bin/python'),__file__,'audit',stage,arm],check=True)
    return dict(score=json.loads((folder/'summary.json').read_text()),passing=json.loads((root/(arm+'-audit.json')).read_text()))
def run(stage):
    root=setup(stage);p=config()
    if stage=='confirmation':assert json.loads((OUT/'development.json').read_text())['passed']
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={a:pool.submit(one,stage,a,path) for a,path in [('usual',BASE),('review',p)]}
        d={a:j.result() for a,j in jobs.items()}
    changes=first_changes(root/'medium/usual',root/'medium/review',SEEDS[stage])
    for e in changes:
        r=load_match(root/'medium/review'/f"match-{e['seed']}.json")['decisions'][e['tick']]
        assert protecting(r['state']) and r.get('proposed_reply') in ('h','l','p')
    a,b=d['review']['score'],d['usual']['score'];v,w=d['review']['passing'],d['usual']['passing']
    passed=bool(changes) and v['offsides']<w['offsides'] and all(a[k]>=b[k] for k in ('clean_wins','wins')) and a['goals_against']<=b['goals_against'] and 10*a['goals_for']>=9*b['goals_for'] and any(v[k]>w[k] for k in ('completion','mean_spell_s','share_pct'))
    save(OUT/(stage+'.json'),dict(first_changes=changes,results=d,passed=passed))
    print(stage,passed,{k:[z['score'][n] for n in ('wins','clean_wins','goals_for','goals_against')]+[z['passing']['offsides'],z['passing']['mean_spell_s']] for k,z in d.items()},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='audit':audit(*sys.argv[2:])
    else:run(sys.argv[1])
