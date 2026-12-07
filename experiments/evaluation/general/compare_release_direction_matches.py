"""Compare two prompts about passing direction on full medium matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, play
from compare_hard_archives import first_changes
from compare_numeric_pass_roles import qualifies
from compare_pass_roles_in_matches import BASE
from compare_pending_pass_matches import verify_one
from match_store import load_match, save
from measure_held_pass_directions import OUT

SEEDS = {"development": list(range(17505,17525)), "confirmation": list(range(17525,17545))}


def player(mode):
    if mode == "usual":
        return BASE
    source = OUT/"players"/mode
    source.mkdir(exist_ok=True,parents=True)
    cfg = json.loads((BASE/"features.json").read_text())
    cfg["passing_target_comparison"]["release_direction"] = mode
    frozen_json(source/"features.json", cfg)
    for name in ("sampler-checkpoint.txt", "tactics.txt"):
        if not (source/name).exists():
            shutil.copyfile(BASE/name,source/name)
        assert (source/name).read_bytes() == (BASE/name).read_bytes()
    return source


def run(stage, modes):
    def one(mode):
        folder = OUT/stage/mode
        if (folder/"summary.json").is_file():
            return json.loads((folder/"summary.json").read_text())
        return play(folder, "medium", "usual", SEEDS[stage], "frozen_comparison", None, None, None, player(mode))
    with ThreadPoolExecutor(max_workers=len(modes)) as pool:
        scores = dict(zip(modes, pool.map(one,modes), strict=True))
    changes = {}; usage={}
    for mode in modes[1:]:
        folder = OUT/stage/mode
        changes[mode] = first_changes(OUT/stage/"usual", folder, SEEDS[stage])
        counts = Counter()
        for seed in SEEDS[stage]:
            g=load_match(folder/f"match-{seed}.json")
            chosen=set()
            for r in g["decisions"]:
                tag=r.get("target_comparison",{})
                if "request" in tag:
                    counts["prompts"]+=1;chosen.add(tag["request"])
                    counts["changed_direction"]+=r["reply"]!=tag["original"]
            counts["pass_requests"]+=len(chosen)
        usage[mode]=counts
    subprocess.run([str(ROOT/".football/bin/python"), __file__, "verify", stage, *modes],check=True)
    eligible=[m for m in modes[1:] if changes[m] and qualifies(scores[m],scores["usual"])]
    selected=max(eligible, key=lambda m:(scores[m]["clean_wins"],-scores[m]["goals_against"],scores[m]["goals_for"])) if eligible else None
    save(OUT/(stage+".json"),dict(scores=scores,selected=selected,changes=changes,cues=usage))
    print(stage,{k:[s[f] for f in ("wins","clean_wins","goals_for","goals_against")] for k,s in scores.items()},selected,flush=True)
    return selected


if __name__=="__main__":
    if sys.argv[1:] and sys.argv[1]=="verify":
        stage=sys.argv[2]
        for mode in sys.argv[3:]:
            with ProcessPoolExecutor(max_workers=3) as pool:
                checks=list(pool.map(verify_one,[OUT/stage/mode/f"match-{s}.json" for s in SEEDS[stage]]))
            save(OUT/stage/(mode+"-verified.json"),checks)
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        frozen_json(OUT/"match-design.json", dict(seeds=SEEDS,method="On the same 20 new full medium seeds compare unchanged play with asking Inkling to reconsider its movement while a ground pass is within 2.6 m of the original passer. Allow unowned animation frames. One prompt applies if Inkling explicitly chose the receiver; the broader prompt also uses the teammate projected on the original heading. Always retain the usual legal movement choice. Change no other game controls. Require unchanged or improved wins and clean wins, at most the same concessions, at least 90% of baseline goals and a strict clean-win or concession improvement. Select once and repeat on 20 further unused medium seeds before official qualification."))
        best=run("development",["usual","named","ground"])
        if best and run("confirmation",["usual",best]):
            from qualify_defensive_trials import qualification
            from qualify_inkling import twenty_clean_wins
            p,result=qualification(OUT/"confirmation"/best, "medium")
            save(OUT/"qualification.json",dict(path=str(p),result=result))
            if result["passed"] and twenty_clean_wins(result["scores"]):
                h,hr=qualification(p,"hard")
                save(OUT/"hard-qualification.json",dict(path=str(h),result=hr))
