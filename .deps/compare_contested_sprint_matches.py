"""Check a sprint-release prompt at tightly marked touches in full hosted matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_numeric_pass_roles import qualifies
from compare_pass_roles_in_matches import BASE
from compare_pending_pass_matches import verify_one
from match_store import load_match,save
from probe_contested_sprint import OUT
from sprint_contested_touch import SYSTEM

SEEDS={"development":list(range(17545,17565)),"confirmation":list(range(17565,17585))}


def run(stage):
    source=OUT/"player";source.mkdir(exist_ok=True,parents=True)
    features=json.loads((BASE/"features.json").read_text())
    features["contested_sprint"]=dict(mode="ours",system=SYSTEM)
    frozen_json(source/"features.json",features)
    for n in ("tactics.txt","sampler-checkpoint.txt"):
        if not (source/n).exists():shutil.copyfile(BASE/n,source/n)
        assert (source/n).read_bytes()==(BASE/n).read_bytes()
    path=OUT/"full-matches"/stage
    def one(arm):
        folder=path/arm
        if (folder/"summary.json").is_file():return json.loads((folder/"summary.json").read_text())
        return play(folder,"medium","usual",SEEDS[stage],"frozen_comparison",None,None,None,BASE if arm=="usual" else source)
    modes=("usual","control")
    with ThreadPoolExecutor(max_workers=2) as pool:
        scores=dict(zip(modes,pool.map(one,modes),strict=True))
    counts=Counter()
    for s in SEEDS[stage]:
        g=load_match(path/"control"/f"match-{s}.json")
        for i,r in enumerate(g["decisions"]):
            if "sprint_touch" in r:
                counts["prompts"]+=1
                if r["reply"]=="R":
                    counts["released"]+=1
                    following=(g["decisions"][i+1]["state"] if i+1<len(g["decisions"]) else g["final_state"])
                    assert "sprint" not in following["sticky"]
    changes=first_changes(path/"usual",path/"control",SEEDS[stage])
    passed=bool(changes and qualifies(scores["control"],scores["usual"]))
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage],check=True)
    save(path.parent/(stage+".json"),dict(scores=scores,counts=counts,changes=changes,passed=passed))
    print(stage,{k:[r[f] for f in ("wins","clean_wins","goals_for","goals_against")] for k,r in scores.items()},counts,passed,flush=True)
    return passed


if __name__=="__main__":
    if sys.argv[1:2]==["verify"]:
        stage=sys.argv[2]
        for arm in ("usual","control"):
            p=OUT/"full-matches"/stage/arm
            with ProcessPoolExecutor(max_workers=3) as pool:
                checks=list(pool.map(verify_one,[p/f"match-{s}.json" for s in SEEDS[stage]]))
            save(p.parent/(arm+"-verified.json"),checks)
    else:
        (OUT/"full-matches").mkdir(exist_ok=True,parents=True)
        frozen_json(OUT/"full-matches/design.json",dict(seeds=SEEDS,method="For a contested controlled ground touch in our own half, the standard player can repeat its current direction at sprint or release sprint on the same heading. Offer one factual prompt per challenge. Keep ordinary play when chasing a loose ball. Compare full games on twenty previously unused medium seeds and replay every frame. Advance only with a strict improvement in clean wins or concessions, no loss in wins or clean wins, no increase in concessions and at least 90% of normal scoring. Repeat on separate new seeds, then official qualification."))
        if run("development") and run("confirmation"):
            from qualify_defensive_trials import qualification
            from qualify_inkling import twenty_clean_wins
            path,r=qualification(OUT/"full-matches/confirmation/control","medium")
            save(OUT/"full-matches/qualification.json",dict(path=str(path),result=r))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                p,h=qualification(path,"hard")
                save(OUT/"full-matches/hard-qualification.json",dict(path=str(p),result=h))
