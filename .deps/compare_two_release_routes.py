"""Show both pass routes symmetrically and test whether it protects clean wins."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_hard_archives import first_changes
from compare_numeric_pass_roles import qualifies
from compare_pass_roles_in_matches import BASE
from compare_pending_pass_matches import verify_one
from compare_release_direction_matches import OUT as PREVIOUS, SEEDS as PREV_SEEDS,player
from match_store import load_match,save

OUT=PREVIOUS/"two-routes"
SEEDS={"development":PREV_SEEDS["development"],"confirmation":list(range(17585,17605))}


def run(stage):
    ref=PREVIOUS/"development/usual" if stage=="development" else OUT/stage/"usual"
    folders={"usual":ref,"routes":OUT/stage/"routes"}
    def one(k):
        folder=folders[k]
        if (folder/"summary.json").exists():return json.loads((folder/"summary.json").read_text())
        return play(folder,"medium","usual",SEEDS[stage],"frozen_comparison",None,None,None,BASE if k=="usual" else player("routes"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        scores=dict(zip(folders,pool.map(one,folders),strict=True))
    changed=first_changes(ref,folders["routes"],SEEDS[stage])
    decisions=0;redirected=0
    for seed in SEEDS[stage]:
        g=load_match(folders["routes"]/f"match-{seed}.json")
        for r in g["decisions"]:
            tag=r.get("target_comparison",{})
            if "other_receiver" in tag:
                decisions+=1;redirected+=r["reply"]!=tag["original"]
    passed=bool(changed and qualifies(scores["routes"],scores["usual"]))
    modes=["routes"] if stage=="development" else list(folders)
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage,*modes],check=True)
    if stage=="development":
        assert len(json.loads((PREVIOUS/stage/"usual-verified.json").read_text()))==len(SEEDS[stage])
    save(OUT/(stage+".json"),dict(scores=scores,changes=changed,prompts=decisions,changed_choice=redirected,passed=passed))
    print(stage,{k:[s[f] for f in ("wins","clean_wins","goals_for","goals_against")] for k,s in scores.items()},passed,flush=True)
    return passed


if __name__=="__main__":
    if sys.argv[1:2]==["verify"]:
        stage=sys.argv[2]
        for k in sys.argv[3:]:
            with ProcessPoolExecutor(max_workers=3) as pool:
                checks=list(pool.map(verify_one,[OUT/stage/k/f"match-{s}.json" for s in SEEDS[stage]]))
            save(OUT/stage/(k+"-verified.json"),checks)
    else:
        OUT.mkdir(exist_ok=True)
        frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="Exploratory follow-up to the one-sided ground-pass direction cue on its existing 20 full medium fixtures. Show comparable candidate receiver, listed role, forward progress, projected distance to a defender on the route and at receipt for both headings. Offer only distinct projected receivers, with alternating display order. Keep the same checkpoint and buttons. Compare with the unmodified player. Require an increase in clean wins or a reduction in concessions, no fewer wins or clean wins, no additional goals against and at least 90 percent of the original goals scored. Confirm on previously unused medium seeds before qualification."))
        if run("development") and run("confirmation"):
            from qualify_defensive_trials import qualification
            from qualify_inkling import twenty_clean_wins
            folder,m=qualification(OUT/"confirmation/routes","medium")
            save(OUT/"qualification.json",dict(path=str(folder),result=m))
            if m["passed"] and twenty_clean_wins(m["scores"]):
                folder,h=qualification(folder,"hard")
                save(OUT/"hard-qualification.json",dict(path=str(folder),result=h))
