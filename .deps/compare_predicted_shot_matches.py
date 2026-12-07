"""Play and audit two frozen teams on paired, previously unused medium seeds."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import sys
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import play
from compare_hard_archives import first_changes
from compare_regain_matches import BASE
from forecast_native_shots import OUT as FORECAST
from match_store import load_match,save
from predicted_shot_defense import SYSTEM,check
from test_predicted_shot_defense import OUT as BRANCH
from trace_native_concessions import source

OUT=BRANCH/"full-matches"
SEEDS={"development":list(range(17105,17125)),"confirmation":list(range(17125,17145))}

def prepare():
    OUT.mkdir(exist_ok=True);player=OUT/"player";player.mkdir(exist_ok=True)
    groups=[json.loads((BRANCH/(s+".json")).read_text())["counts"] for s in ("official","test_new")]
    assert all(g["block"]["changed"]>=5 and g["block"]["ga"]<=g["usual"]["ga"] and g["block"]["opponent_penalties"]<=g["usual"]["opponent_penalties"] for g in groups)
    assert sum(g["block"]["ga"]-g["usual"]["ga"] for g in groups)<0
    assert sum(g["block"]["gf"]-g["usual"]["gf"] for g in groups)>=0
    cfg=dict(json.loads((BASE/"features.json").read_text()),predicted_shot_defense=dict(system=SYSTEM,forecast=json.loads((FORECAST/"model.json").read_text())))
    frozen_json(player/"features.json",cfg)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (player/name).exists():shutil.copyfile(BASE/name,player/name)
        assert (player/name).read_bytes()==(BASE/name).read_bytes()
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Play full paired local medium games using the same hosted Inkling checkpoint. Frozen candidate uses the coming-shot prompt at natural opportunities. Compare to the deployed score-aware player. Require at least one real change at a verified warning, no fewer wins or clean wins, no additional concessions, at least 90% of prior scoring and strictly better clean wins or fewer concessions. Replicate on a fresh group before official medium qualification."))
    return player,cfg

def reconstruction():
    _,cfg=prepare();counts={}
    for name in ("official","test_new"):
        expected=json.loads((BRANCH/(name+"-positions.json")).read_text());opened=[]
        for p in sorted(source(name).glob("match-*.json")):
            g=load_match(p);g["features"]=cfg
            for i,r in enumerate(g["decisions"]):
                cue,marker=check(g,i,r["reply"])
                if marker:r["shot_check"]=marker
                if cue and "opened_for" in marker:opened.append(dict(seed=g["seed"],tick=i,**cue))
        order=lambda e:(e["seed"],e["tick"])
        assert sorted(opened,key=order)==sorted(expected,key=order)
        counts[name]=len(opened)
    save(OUT/"routing-verified.json",counts);print(counts,flush=True)

def main(stage):
    player,_=prepare()
    assert json.loads((OUT/"routing-verified.json").read_text())==dict(official=24,test_new=25)
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["passed"]
    root=OUT/stage/"medium";seeds=SEEDS[stage]
    def arm(m,profile):
        summary=root/m/"summary.json"
        if summary.exists():return json.loads(summary.read_text())
        return play(root/m,"medium","usual",seeds,"unused_frozen_comparison",None,None,None,profile)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(arm,m,p) for m,p in (("usual",BASE),("block",player))}
        results={m:job.result() for m,job in jobs.items()}
    changes=first_changes(root/"usual",root/"block",seeds);choices=Counter()
    for seed in seeds:
        rs=load_match(root/"block"/f"match-{seed}.json")["decisions"]
        for r in rs:
            flag=r.get("shot_check")
            if not flag or not flag["offered"]:continue
            kind="opening" if "opened_for" in flag else "follow"
            choices[kind]+=1;choices[kind+"_changed"]+=flag["original"]!=r["reply"]
        for c in changes:
            if c["seed"]!=seed:continue
            f=rs[c["tick"]]["shot_check"]
            assert f["offered"] and "opened_for" in f and f["original"]==c["before"]
    a,b=results["block"],results["usual"]
    prior=root/"incomplete-before-switch-menu-fix"
    if prior.is_dir():
        checked=[]
        for old in sorted(prior.glob("match-*.json")):
            earlier,later=load_match(old),load_match(root/"block"/old.name)
            assert earlier["score"]==later["score"] and earlier["final_state"]==later["final_state"]
            assert earlier["decisions"]==later["decisions"]
            checked.append(earlier["seed"])
        save(OUT/stage/"reproduced-pre-fix-games.json",checked)
    passed=(bool(changes) and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and 10*a["goals_for"]>=9*b["goals_for"] and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"]))
    save(OUT/(stage+".json"),dict(passed=passed,results=results,choices=choices,changes=changes))
    print(stage,passed,{m:[v[k] for k in ("wins","clean_wins","goals_for","goals_against")] for m,v in results.items()},choices,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="check":reconstruction()
    else:main(sys.argv[1])
