"""Validate a choice to ease off a repeated sprint in a closing lane on medium."""
import json
import shutil

from check_repeated_sprint_in_traffic import OUT as PROBE
from compare_clean_defenses import frozen_json
from compare_regain_first_headings import player as previous, run
from match_store import load_match, save
from sprint_contested_touch import TRAFFIC_SYSTEM

OUT=PROBE/"matches"
SEEDS={"development":list(range(17845,17865)),"confirmation":list(range(17865,17885))}


def player(mode):
    base=previous("space")
    if mode=="usual":
        return base
    folder=OUT/"player"
    folder.mkdir(exist_ok=True)
    cfg=json.loads((base/"features.json").read_text())
    cfg["contested_sprint"]=dict(mode="repeat_in_traffic",system=TRAFFIC_SYSTEM)
    frozen_json(folder/"features.json",cfg)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (folder/name).exists():
            shutil.copyfile(base/name,folder/name)
        assert (base/name).read_bytes()==(folder/name).read_bytes()
    return folder


def count(stage):
    released=offered=0
    for n in SEEDS[stage]:
        g=load_match(OUT/stage/"traffic"/f"match-{n}.json")
        rows=g["decisions"]
        for i,row in enumerate(rows):
            if row.get("sprint_touch",{}).get("phase")!="ease":
                continue
            offered+=1
            if row["reply"]=="R":
                released+=1
                s=rows[i+1]["state"] if i+1<len(rows) else g["final_state"]
                assert "sprint" not in s["sticky"]
    save(OUT/(stage+"-usage.json"),dict(offers=offered,releases=released))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,system=TRAFFIC_SYSTEM,method=
        "From the existing ranked-passing player, offer a choice only when its ordinary reply repeats sprint, "
        "the controlled player has a ground ball in our half, and the nearest opponent is within 4 m and "
        "projected within 2.5 m in 0.4 seconds. Offer releasing sprint on the existing heading. If selected, "
        "Inkling may maintain normal speed or accelerate again if sprint is proposed in the next second. "
        "Require held-out gains in either clean wins or conceded goals, no fewer wins or clean wins, no extra "
        "goals conceded and at least 90 percent of scoring in full paired medium matches. Qualify only after "
        "two independent 20-game comparisons. Hard requires 20 clean medium wins."))
    for stage in SEEDS:
        best=run(stage,("usual","traffic"),OUT,SEEDS,player)
        count(stage)
        if best is None:
            break
    else:
        from qualify_defensive_trials import qualification
        from qualify_inkling import twenty_clean_wins
        folder,medium=qualification(OUT/"confirmation/traffic","medium")
        save(OUT/"qualification.json",dict(path=str(folder),result=medium))
        if medium["passed"] and twenty_clean_wins(medium["scores"]):
            folder,hard=qualification(folder,"hard")
            save(OUT/"hard-qualification.json",dict(path=str(folder),result=hard))
