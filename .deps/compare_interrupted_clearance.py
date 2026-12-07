"""Test the queued-kick warning on unconditional medium games with the same hosted checkpoint."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import play,ROOT
from compare_hard_archives import first_changes
from compare_regain_matches import BASE
from finish_interrupted_clearance_matches import OUT as CONTINUATION
from interrupted_pass_aim import SYSTEM,read
from match_store import load_match,save
from test_interrupted_pass_aim import OUT as BRANCH,plan,files

OUT=BRANCH/"unconditional-medium"
SEEDS={"development":list(range(17225,17245)),"confirmation":list(range(17245,17265))}


def routing():
    OUT.mkdir(exist_ok=True)
    groups=("focal","official_other","test_new","training_early","training_later","development","confirmation")
    stats={}
    for group in groups:
        es=plan(group);got=[]
        for p in files(group):
            g=load_match(p);rs=g["decisions"]
            for i,r in enumerate(rs):
                text,tag=read(rs,i,r["reply"])
                if tag:
                    r["interrupted_pass"]=tag
                    if "opened_for" in tag:got.append((g["seed"],i,text))
        expected={(e["seed"],e["tick"],e["text"]) for e in es}
        if group=="focal":got=[k for k in got if (k[0],k[1]) in {(e["seed"],e["tick"]) for e in es}]
        assert set(got)==expected
        stats[group]=len(got)
    save(OUT/"routing.json",stats);print(stats,flush=True)


def audit(stage):
    from verify_pass_review_matches import check
    root=OUT/stage
    for arm in ("wide","usual"):
        paths=[root/"medium"/arm/f"match-{seed}.json" for seed in SEEDS[stage]]
        with ProcessPoolExecutor(max_workers=3) as pool:verified=list(pool.map(check,paths))
        assert all(r["frames"]==r["verified_decisions"]==3001 for r in verified)
        save(root/(arm+"-verified.json"),verified)


def run(stage):
    groups=[json.loads((CONTINUATION/(m+".json")).read_text())["scores"] for m in ("current","archive_a","archive_b")]
    total={arm:Counter({k:sum(r[arm][k] for r in groups) for k in ("goals_for","goals_against","clean_wins","wins")}) for arm in ("usual","wide")}
    a,b=total["wide"],total["usual"]
    assert a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"] and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]) and 10*a["goals_for"]>=9*b["goals_for"]
    assert json.loads((OUT/"routing.json").read_text())["focal"]==1
    if stage=="confirmation":assert json.loads((OUT/"development.json").read_text())["passed"]
    p=OUT/"player";p.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Play each complete medium seed with the score-aware incumbent and with the added interrupted-pass cue. The same hosted checkpoint chooses every action. Require a real changed choice, at least as many wins and clean wins, no more total concessions and at least 90% of goals scored. Advance only for strictly fewer goals conceded or strictly more clean wins. Repeat on the next disjoint 20 before official qualification."))
    frozen_json(p/"features.json",dict(json.loads((BASE/"features.json").read_text()),interrupted_pass_aim=dict(system=SYSTEM)))
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (p/name).exists():shutil.copyfile(BASE/name,p/name)
        assert (p/name).read_bytes()==(BASE/name).read_bytes()
    root=OUT/stage/"medium"
    def one(arm,source):
        d=root/arm
        if (d/"summary.json").exists():return json.loads((d/"summary.json").read_text())
        return play(d,"medium","usual",SEEDS[stage],"unused_frozen_comparison",None,None,None,source)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(one,m,src) for m,src in (("usual",BASE),("wide",p))}
        scores={m:j.result() for m,j in jobs.items()}
    diffs=first_changes(root/"usual",root/"wide",SEEDS[stage]);counts=Counter()
    for seed in SEEDS[stage]:
        rows=load_match(root/"wide"/f"match-{seed}.json")["decisions"]
        for r in rows:
            tag=r.get("interrupted_pass")
            if tag:
                label="opening" if "opened_for" in tag else "follow"
                counts[label]+=1;counts[label+"_changed"]+=r["reply"]!=tag["original"]
        for e in diffs:
            if e["seed"]==seed:assert rows[e["tick"]]["interrupted_pass"]["original"]==e["before"]
    a,b=scores["wide"],scores["usual"]
    passed=(bool(diffs) and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"] and a["goals_against"]<=b["goals_against"]
            and (a["goals_against"]<b["goals_against"] or a["clean_wins"]>b["clean_wins"]) and 10*a["goals_for"]>=9*b["goals_for"])
    save(OUT/(stage+".json"),dict(passed=passed,scores=scores,changes=diffs,choices=counts))
    print(stage,passed,[(m,[s[k] for k in ("wins","clean_wins","goals_for","goals_against")]) for m,s in scores.items()],flush=True)
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"audit",stage],check=True)


if __name__=="__main__":
    if sys.argv[1]=="routing":routing()
    elif sys.argv[1]=="audit":audit(sys.argv[2])
    else:run(sys.argv[1])
