"""Test whether two changes to different phases of a possession complement one another."""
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
from compare_release_direction_matches import player as direction_player
from match_store import save
from probe_contested_sprint import OUT as SPRINT

OUT=SPRINT.parent/"pass-and-first-touch"
SEEDS={"development":list(range(17605,17625)),"confirmation":list(range(17625,17645))}


def prepare():
    sites={"usual":BASE,"routes":direction_player("routes"),"sprint":SPRINT/"player"}
    combined=OUT/"player";combined.mkdir(parents=True,exist_ok=True)
    features={k:json.loads((p/"features.json").read_text()) for k,p in sites.items()}
    assert {k:v for k,v in features["sprint"].items() if k!="contested_sprint"}==features["usual"]
    base=features["routes"].copy();base["contested_sprint"]=features["sprint"]["contested_sprint"]
    frozen_json(combined/"features.json",base)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        assert len({(p/name).read_bytes() for p in sites.values()})==1
        if not (combined/name).exists():shutil.copyfile(BASE/name,combined/name)
        assert (combined/name).read_bytes()==(BASE/name).read_bytes()
    return dict(sites,both=combined)


def run(stage, modes):
    sites=prepare()
    def one(mode):
        folder=OUT/stage/mode
        if (folder/"summary.json").is_file():return json.loads((folder/"summary.json").read_text())
        return play(folder,"medium","usual",SEEDS[stage],"frozen_comparison",None,None,None,sites[mode])
    with ThreadPoolExecutor(max_workers=2) as pool:
        scores=dict(zip(modes,pool.map(one,modes),strict=True))
    changed={k:first_changes(OUT/stage/k,OUT/stage/"both",SEEDS[stage]) for k in modes if k!="both"}
    passed=all(changed[k] and qualifies(scores["both"],scores[k]) for k in changed)
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",stage,*modes],check=True)
    save(OUT/(stage+".json"),dict(scores=scores,first_changes=changed,passed=bool(passed)))
    print(stage,{k:[x[q] for q in ("wins","clean_wins","goals_for","goals_against")] for k,x in scores.items()},bool(passed),flush=True)
    return passed


if __name__=="__main__":
    if sys.argv[1:2]==["verify"]:
        stage=sys.argv[2]
        for mode in sys.argv[3:]:
            with ProcessPoolExecutor(max_workers=3) as pool:
                checks=list(pool.map(verify_one,[OUT/stage/mode/f"match-{s}.json" for s in SEEDS[stage]]))
            save(OUT/stage/(mode+"-verified.json"),checks)
    else:
        OUT.mkdir(exist_ok=True)
        frozen_json(OUT/"design.json",dict(seeds=SEEDS,method="The two-receiver pass prompt and the controlled-touch sprint prompt each improved wins, clean wins and concessions on its development set. Freeze the combination before checking those prompts' separate confirmation results. On unused medium seeds compare the incumbent, each change alone and both together on identical games. Require more clean wins or fewer conceded goals than each comparator, with no fewer wins or clean wins, no more conceded goals and at least 90% of its scoring. Repeat a passing combination on fresh fixtures before official medium qualification."))
        if sys.argv[1:2]==["design"]:
            prepare()
        else:
            modes=["both","usual","routes","sprint"]
            if run("development",modes) and run("confirmation",modes):
                from qualify_defensive_trials import qualification
                from qualify_inkling import twenty_clean_wins
                f,m=qualification(OUT/"confirmation/both","medium")
                save(OUT/"qualification.json",dict(path=str(f),result=m))
                if m["passed"] and twenty_clean_wins(m["scores"]):
                    f,h=qualification(f,"hard")
                    save(OUT/"hard-qualification.json",dict(path=str(f),result=h))
