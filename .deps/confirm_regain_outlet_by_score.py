"""Retest the high-goal-difference outlet and compare using it only after taking the lead."""
from concurrent.futures import ProcessPoolExecutor
import json
import shutil

from compare_clean_defenses import frozen_json
from compare_first_outlet_under_pressure import OUT as SOURCE,player as previous
from compare_regain_first_headings import run
from match_store import load_match,save

OUT=SOURCE/"protect-a-lead"
SEEDS={"development":list(range(18085,18105)),"confirmation":list(range(18105,18125))}


def player(mode):
    if mode in ("usual","outlet"):
        return previous(mode)
    src=previous("outlet")
    output=OUT/"lead-player"
    output.mkdir(exist_ok=True,parents=True)
    fs=json.loads((src/"features.json").read_text())
    fs["passing_target_comparison"]["first_outlet_while_ahead"]=True
    frozen_json(output/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (output/name).exists():
            shutil.copyfile(src/name,output/name)
        assert (src/name).read_bytes()==(output/name).read_bytes()
    return output


def check_pair(job):
    stage,seed=job
    ref=load_match(OUT/stage/"usual"/f"match-{seed}.json")
    other=load_match(OUT/stage/"ahead"/f"match-{seed}.json")
    diverged=False
    counts=[0,0]
    for a,b in zip(ref["decisions"],other["decisions"],strict=True):
        s=b["state"]
        lead=s["score"][0]>s["score"][1]
        tag=b.get("target_comparison",{})
        if tag.get("first_outlet"):
            assert lead
            counts[0]+=1
            counts[1]+=b["reply"]!=tag["original"]
        if not diverged:
            assert a["state"]==s
            if a["reply"]!=b["reply"]:
                assert tag.get("first_outlet") and lead
                diverged=True
    return counts


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method=
        "In a prior 20-game experiment the moving outlet after a tightly challenged regain gave 17 clean wins "
        "and 71 goals for to 2 against, including a 0-0 draw. Freeze the whole policy and replicate on 20 different "
        "medium seeds. A second arm shows the identical offer only when leading. Until its first leading intervention "
        "the lead-only arm must reproduce the incumbent exactly. Compare all three on new paired fixtures. Advance "
        "only for better clean wins or fewer conceded goals, without fewer wins or clean wins, additional concessions "
        "or dropping more than 10% of scoring. Confirm on 20 more unused seeds, then official medium. Only 20/20 "
        "official clean medium wins qualify for hard."))
    modes=["usual","outlet","ahead"]
    for stage in SEEDS:
        best=run(stage,modes,OUT,SEEDS,player)
        if "ahead" in modes:
            with ProcessPoolExecutor(max_workers=2) as pool:
                counts=list(pool.map(check_pair,[(stage,seed) for seed in SEEDS[stage]]))
            save(OUT/(stage+"-lead-check.json"),{"matches":len(counts),"offered":sum(a for a,b in counts),"changed":sum(b for a,b in counts)})
        if best is None:
            return
        modes=["usual",best]
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    p,m=qualification(OUT/"confirmation"/best,"medium")
    save(OUT/"qualification.json",dict(path=str(p),result=m))
    if m["passed"] and twenty_clean_wins(m["scores"]):
        p,h=qualification(p,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(p),result=h))


if __name__=="__main__":
    main()
