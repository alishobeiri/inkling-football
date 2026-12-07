"""Test the attacking window while level or behind; use the existing lead-protecting player once ahead."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import json,shutil,subprocess,sys
import compare_early_onside as experiment
from compare_dribble_pursuit import ROOT,play
from compare_clean_defenses import frozen_json
from compare_hard_archives import first_changes
from compare_regain_matches import SEEDS,BASE
from match_store import load_match,save
from early_onside_pass import SYSTEM
from measure_offside_possession import metrics

EARLY=experiment.OUT
OUT=EARLY/'level-or-behind'
def setup(stage):
    d=OUT/stage/'medium';d.mkdir(exist_ok=True,parents=True)
    base=(EARLY/stage/'medium/usual').resolve()
    if not base.is_dir():base=experiment.REGAINS/'full-matches'/stage/'medium/usual'
    if not (d/'usual').is_symlink():(d/'usual').symlink_to(base,target_is_directory=True)
    (OUT/stage/'referee').mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(seeds=SEEDS,description="The first early-passing experiment increased goals and wins in development, but conceded more. Offer the same projected onside early ground pass only while level or behind. Immediately return to the incumbent once ahead. This follow-up uses the same development fixtures and must pass a separate fresh confirmation before qualification.",gate="Fewer actual offsides, same or more wins and clean wins, same or fewer goals conceded, at least 90% of goals scored, positive change to pass completion, possession length or possession share, and a verified different action."))
    cfg=dict(json.loads((BASE/'features.json').read_text()),early_onside_pass=dict(system=SYSTEM),protected_early_pass=True)
    p=OUT/'player';p.mkdir(exist_ok=True)
    frozen_json(p/'features.json',cfg)
    for f in ('tactics.txt','sampler-checkpoint.txt'):
        if not (p/f).exists():shutil.copyfile(BASE/f,p/f)
    return p
def run(stage):
    src=setup(stage);root=OUT/stage;seed=SEEDS[stage]
    if stage=='confirmation':assert json.loads((OUT/'development.json').read_text())['passed']
    early=root/'medium/early';base=root/'medium/usual'
    def runone(pair):
        arm,folder,source=pair
        if not (folder/'summary.json').exists():play(folder.resolve(),'medium','usual',seed,'unused_frozen_comparison',None,None,None,source)
        if arm=='usual':
            for p in (EARLY/stage/'referee').glob('medium-usual-*.json'):
                ref=root/'referee'/p.name
                if not ref.exists():ref.symlink_to(p)
        subprocess.run([str(ROOT/'.football/bin/python'),__file__,'audit',stage,arm],check=True)
        return dict(score=json.loads((folder/'summary.json').read_text()),passing=json.loads((root/(arm+'-audit.json')).read_text()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=pool.map(runone,[('early',early,src),('usual',base,BASE)])
    changes=first_changes(base,early,seed)
    for v in a['passing']['choices']:
        assert v['seed'] in seed
    for d in changes:
        r=load_match(early/f"match-{d['seed']}.json")['decisions'][d['tick']]
        assert r['state']['score'][0]<=r['state']['score'][1] and r['reply']=='p' and r['early_reply']==d['before']
    v,w=a['passing'],b['passing'];s,t=a['score'],b['score']
    passed=bool(changes) and v['offsides']<w['offsides'] and all(s[k]>=t[k] for k in ('wins','clean_wins')) and s['goals_against']<=t['goals_against'] and 10*s['goals_for']>=9*t['goals_for'] and any(v[k]>w[k] for k in ('mean_spell_s','share_pct','completion'))
    save(OUT/(stage+'.json'),dict(passed=passed,first_changes=changes,results=dict(early=a,usual=b)))
    print(stage,passed,[s[k] for k in ('wins','clean_wins','goals_for','goals_against')],v['offsides'],w['offsides'],flush=True)
def audit(stage,arm):
    root=OUT/stage
    result=root/(arm+'-audit.json')
    if result.exists():return
    if arm=='usual' and (EARLY/stage/'usual-audit.json').exists():
        result.symlink_to(EARLY/stage/'usual-audit.json')
        return
    with ProcessPoolExecutor(max_workers=2) as pool:data=list(pool.map(experiment.audit_one,[(root,arm,s) for s in SEEDS[stage]]))
    c=sum((x for x,_,_ in data),Counter());sp=sum((y for _,y,_ in data),Counter());choices=[v for _,_,e in data for v in e]
    save(result,dict(offsides=c['all_offsides'],passes=c['pass_requests'],completed=c['reached_teammate'],completion=100*c['reached_teammate']/c['pass_requests'],
                **metrics(sp),offers=len(choices),choices=choices))
if __name__=='__main__':
    if sys.argv[1]=='audit':audit(*sys.argv[2:])
    else:run(sys.argv[1])
