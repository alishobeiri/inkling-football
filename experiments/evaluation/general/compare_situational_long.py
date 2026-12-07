"""Compare long-pass review in the attacking half or with a viable onside support route."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from pathlib import Path
import json,sys,subprocess,shutil
from compare_long_offsides import OUT as BROAD
from compare_regain_matches import OUT as REGAIN,BASE,SEEDS
from compare_early_onside import OUT as EARLY
from compare_dribble_pursuit import ROOT,play
from compare_clean_defenses import frozen_json
from compare_hard_archives import first_changes
from match_store import save,load_match
from actual_pass_results import sample
from measure_offside_possession import fixture,metrics
from audit_referee_offsides import inspect

OUT=BROAD/'selective'
def prepare(stage):
    root=OUT/stage;d=root/'medium';d.mkdir(exist_ok=True,parents=True)
    target=REGAIN/'full-matches'/stage/'medium/usual'
    if not (d/'usual').is_symlink():(d/'usual').symlink_to(target,target_is_directory=True)
    (root/'referee').mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(seeds=SEEDS,modes=['attack','support'],description="The broad lead-protecting long-pass warning cut medium attacking offsides on development and improved clean wins but increased total concessions. Keep the same warning in the attacking half only, or only with an open safer onside ground outlet and time to turn. Keep the existing short-pass and score conditions unchanged. Respect the original support route through the kick. Rank candidates on development only by clean wins, fewer concessions, fewer attacking offsides, then goals scored. Require verified changed decisions, fewer actual attacking offsides, equal or more wins and clean wins, no additional concessions, at least 90% of incumbent scoring and improvement in possession length, completion or possession share. Replicate on fresh paired seeds before qualification."))
    return root
def source(m):
    if m=='usual':return BASE
    fs=json.loads((BROAD/'player/features.json').read_text())
    p=OUT/'players'/m;p.mkdir(parents=True,exist_ok=True)
    frozen_json(p/'features.json',dict(fs,situational_long_review=m))
    for k in ('tactics.txt','sampler-checkpoint.txt'):
        if not (p/k).exists():shutil.copyfile(BASE/k,p/k)
        assert (p/k).read_bytes()==(BASE/k).read_bytes()
    return p
def audit_one(arg):
    stage,m,n=arg;root=OUT/stage;p=root/'medium'/m/f'match-{n}.json'
    ref=root/'referee'/f'medium-{m}-{p.name}'
    if not ref.exists():
        # If a candidate actually took the same every action on the same native seed, its referee calls are identical.
        g=load_match(p);reused=False
        for prev,folder in [('usual',EARLY/stage),('review',BROAD/stage)]:
            other=folder/'medium'/prev/p.name;record=folder/'referee'/f'medium-{prev}-{p.name}'
            if not other.exists() or not record.exists():continue
            old=load_match(other)
            if g['score']==old['score'] and len(g['decisions'])==len(old['decisions']) and all(x['reply']==y['reply'] and x['state']==y['state'] for x,y in zip(g['decisions'],old['decisions'],strict=True)) and g['final_state']==old['final_state']:
                ref.symlink_to(record);reused=True;break
        if not reused:save(ref,inspect(p))
    _,_,c=sample((root,'medium',m,n));_,_,_,s=fixture((root,'medium',m,n))
    return c,s
def audit(stage,m):
    root=OUT/stage;dest=root/(m+'-audit.json')
    if dest.exists():return
    if m=='usual' and (BROAD/stage/'usual-audit.json').exists():
        dest.symlink_to(BROAD/stage/'usual-audit.json')
        return
    with ProcessPoolExecutor(max_workers=2) as pool:rs=list(pool.map(audit_one,[(stage,m,n) for n in SEEDS[stage]]))
    c=sum((x for x,_ in rs),Counter());tot=sum((x for _,x in rs),Counter())
    save(dest,dict(offsides=c['all_offsides'],attempts=c['pass_requests'],completed=c['reached_teammate'],completion=100*c['reached_teammate']/c['pass_requests'],**metrics(tot)))
def arm(stage,m):
    root=OUT/stage;folder=(root/'medium'/m).resolve()
    src=source(m)
    if not (folder/'summary.json').exists():play(folder,'medium','usual',SEEDS[stage],'unused_frozen_comparison',None,None,None,src)
    subprocess.run([str(ROOT/'.football/bin/python'),__file__,'audit',stage,m],check=True)
    return dict(score=json.loads((folder/'summary.json').read_text()),passing=json.loads((root/(m+'-audit.json')).read_text()))
def main(stage):
    root=prepare(stage)
    arms=['usual','attack','support'] if stage=='development' else ['usual',json.loads((OUT/'development.json').read_text())['selected']]
    assert all(arms)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={m:pool.submit(arm,stage,m) for m in arms};rs={m:j.result() for m,j in jobs.items()}
    b=rs['usual']['score'];q=rs['usual']['passing'];eligible=[]
    for m in arms[1:]:
        a=rs[m]['score'];p=rs[m]['passing'];dif=first_changes(root/'medium/usual',root/'medium'/m,SEEDS[stage]);rs[m]['first_changes']=dif
        if dif and p['offsides']<q['offsides'] and a['wins']>=b['wins'] and a['clean_wins']>=b['clean_wins'] and a['goals_against']<=b['goals_against'] and 10*a['goals_for']>=9*b['goals_for'] and any(p[k]>q[k] for k in ('completion','share_pct','mean_spell_s')):eligible.append(m)
    best=max(eligible,key=lambda m:(rs[m]['score']['clean_wins'],-rs[m]['score']['goals_against'],-rs[m]['passing']['offsides'],rs[m]['score']['goals_for']),default=None)
    save(OUT/(stage+'.json'),dict(selected=best,results=rs))
    print(stage,best,{m:[r['score'][k] for k in ('wins','clean_wins','goals_for','goals_against')]+[r['passing']['offsides']] for m,r in rs.items()},flush=True)
if __name__=='__main__':
    if sys.argv[1]=='audit':audit(*sys.argv[2:])
    else:main(sys.argv[1])
