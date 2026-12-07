"""Play the mixed held fixture for the frozen central-passing rule from kickoff."""
import shutil
import subprocess
import sys
from pathlib import Path

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_pending_pass_matches import verify_one
from learn_early_pass_terminal_return import OUT, STUDY
from match_store import load_match,save
from play_crowded_warning import read


def main():
    rule = read(OUT/"selection.json")["rule"]
    assert rule == "central"
    source = STUDY/"player"
    profile = OUT/"central-player"
    profile.mkdir(exist_ok=True)
    features = read(source/"features.json")
    features["lead_contact"]["early_ground_outlet"]["max_width_m"] = 15
    frozen_json(profile/"features.json",features)
    for filename in ("sampler-checkpoint.txt","tactics.txt"):
        if not (profile/filename).exists():
            shutil.copyfile(source/filename,profile/filename)
        assert (profile/filename).read_bytes() == (source/filename).read_bytes()
    seeds = read(OUT/"report.json")["groups"]["independent"]["conditional"]["mixed"]
    for seed in seeds:
        dest = OUT / f"held-{seed}"
        play(dest,"hard","usual",[seed],"frozen",None,None,None,profile)
        subprocess.run([str(ROOT/".football/bin/python"),__file__,"--verify",str(dest/f"match-{seed}.json")],check=True)
        game = load_match(dest/f"match-{seed}.json")
        verified, = read(dest/"verified-decisions.json")
        assert game["seed"]==verified["seed"]==seed and verified["verified_decisions"]==3001
        from shot_preparation import metres
        assert all(abs(metres(row["state"]["ball"])[1])<=15 for row in game["decisions"] if row.get("early_ground_outlet"))
        frozen_json(OUT / f"resolved-{seed}.json",dict(seed=seed,score=game["score"],rule=rule,verified_decisions=3001))


if __name__=="__main__":
    if sys.argv[1:2]==["--verify"]:
        path=Path(sys.argv[2])
        save(path.parent/"verified-decisions.json",[verify_one(path)])
    else:
        main()
