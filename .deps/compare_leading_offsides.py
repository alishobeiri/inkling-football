"""Evaluate selective short-pass warnings while protecting a lead on full medium fixtures."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
import json
from math import log
from pathlib import Path
import shutil,subprocess,sys
from compare_clean_defenses import CURRENT,PRIOR,SEEDS,frozen_json,first_changes
from compare_dribble_pursuit import ROOT,play
from audit_referee_offsides import inspect
from actual_pass_results import sample
from measure_offside_possession import fixture,metrics
from match_store import load_match,save
from protect_lead_pass import protecting

OUT=ROOT/"runs/hard-development/offside-attempt-risk/lead-aware-short-passes"
MODES=("usual","score","support")
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(stages=SEEDS,arms={"usual":"Frozen offside-aware incumbent","score":"Recheck marginal short passes when up by two or when ahead in the second half","support":"Same score condition, only when an onside ground outlet is open and there is room to make the turn; finish the chosen support route with fresh onside and lane checks."},
        selection="Compare complete paired medium games. Require strictly fewer actual attacking offside calls; no fewer wins or clean wins, no more goals conceded, at least 90 percent of goals scored, and an increase in pass completion percentage, controlled-possession share or mean possession spell. Rank eligible candidates by clean wins, fewest goals conceded, fewest attacking offsides, then goals scored. Repeat on fresh medium games before official qualification."))
    base=OUT/"development/medium";base.mkdir(parents=True,exist_ok=True)
    if not (base/"usual").exists():(base/"usual").symlink_to(PRIOR/"medium/usual",target_is_directory=True)
    assert (base/"usual").resolve()==(PRIOR/"medium/usual").resolve()
    return json.loads((CURRENT/"features.json").read_text())

def referee_one(args):
    root,m,s=args
    p=root/"medium"/m/f"match-{s}.json"
    ref=root/"referee"/f"medium-{m}-{p.name}"
    if not ref.exists():
        if p.parent.is_symlink():
            ref.symlink_to(PRIOR/"referee"/ref.name)
            assert ref.is_file()
        else:save(ref,inspect(p))
    _,_,pas=sample((root,"medium",m,s))
    _,_,_,sp=fixture((root,"medium",m,s))
    return pas,sp

def audit(stage,m):
    root=OUT/stage
    (root/"referee").mkdir(exist_ok=True)
    passes=Counter();poss=Counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for a,b in pool.map(referee_one,[(root,m,s) for s in SEEDS[stage]]):passes.update(a);poss.update(b)
    report=dict(offsides=passes["all_offsides"],attempts=passes["pass_requests"],completed=passes["reached_teammate"],
        completion_pct=100*passes["reached_teammate"]/passes["pass_requests"],**metrics(poss))
    save(root/(m+"-possession.json"),report)

def one(stage,m,current):
    d=OUT/stage/"medium"/m
    if not (d/"summary.json").exists():
        cfg=dict(current)
        if m!="usual":cfg["protect_lead_pass"]=dict(mode=m,short_cut=log(.10/.90))
        source=OUT/"players"/m;source.mkdir(parents=True,exist_ok=True)
        frozen_json(source/"features.json",cfg)
        for f in ("sampler-checkpoint.txt","tactics.txt"):
            if not (source/f).exists():shutil.copyfile(CURRENT/f,source/f)
            assert (source/f).read_bytes()==(CURRENT/f).read_bytes()
        play(d,"medium","usual",SEEDS[stage],"frozen_comparison",None,None,None,source)
    score=json.loads((d/"summary.json").read_text())
    print(stage,m,[score[k] for k in ("wins","clean_wins","goals_for","goals_against")],flush=True)
    if not (OUT/stage/(m+"-possession.json")).exists():
        subprocess.run([str(ROOT/".football/bin/python"),__file__,"audit",stage,m],check=True)
    rate=json.loads((OUT/stage/(m+"-possession.json")).read_text())
    result=dict(score=score,passing=rate)
    if m!="usual":
        diffs=first_changes(OUT/stage/"medium/usual",d,SEEDS[stage])
        for item in diffs:
            g=load_match(d/f"match-{item['seed']}.json")
            assert item["before"]=="p" and protecting(g["decisions"][item["tick"]]["state"])
        result["first_changes"]=diffs
    return result

def eligible(a,b):
    c,d=a["score"],b["score"];p,q=a["passing"],b["passing"]
    return (bool(a["first_changes"]) and p["offsides"]<q["offsides"] and c["wins"]>=d["wins"]
            and c["clean_wins"]>=d["clean_wins"] and c["goals_against"]<=d["goals_against"]
            and 10*c["goals_for"]>=9*d["goals_for"]
            and any(p[k]>q[k] for k in ("completion_pct","share_pct","mean_spell_s")))

def run(stage):
    current=prepare()
    if stage=="design":return
    modes=MODES if stage=="development" else ["usual",json.loads((OUT/"development.json").read_text())["selected"]]
    assert all(modes)
    results={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(one,stage,m,current):m for m in modes}
        for f in as_completed(futures):results[futures[f]]=f.result()
    winners=[m for m in modes[1:] if eligible(results[m],results["usual"])]
    best=max(winners,key=lambda m:(results[m]["score"]["clean_wins"],-results[m]["score"]["goals_against"],
                 -results[m]["passing"]["offsides"],results[m]["score"]["goals_for"]),default=None)
    save(OUT/(stage+".json"),dict(results=results,selected=best))
    print(stage,"selected",best,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="audit":audit(*sys.argv[2:])
    else:run(sys.argv[1])
