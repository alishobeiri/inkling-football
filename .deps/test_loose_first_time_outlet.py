"""Apply the same short-pass context only after the opponent actually releases the ball."""
from collections import Counter
import json
import shutil

from compare_clean_defenses import frozen_json
from compare_regain_first_headings import run
from match_store import load_match,save
from test_first_time_regain_outlet import OUT as SOURCE,player as reference

OUT=SOURCE/"loose-ball-only"
SEEDS={"development":list(range(18305,18325)),"confirmation":list(range(18325,18345))}


def player(mode):
    if mode=="usual":
        return reference(mode)
    base=reference("early");path=OUT/"player"
    path.mkdir(parents=True,exist_ok=True)
    fs=json.loads((base/"features.json").read_text())
    fs["passing_target_comparison"]["regain_outlet_loose_only"]=True
    frozen_json(path/"features.json",fs)
    for n in ("sampler-checkpoint.txt","tactics.txt"):
        if not (path/n).exists():
            shutil.copyfile(base/n,path/n)
        assert (path/n).read_bytes()==(base/n).read_bytes()
    return path


def main():
    player("loose")
    frozen_json(OUT/"design.json",dict(seeds=SEEDS,method=
        "The broad context produced more goals and completed passes but more goals against in full matches. "
        "In the mechanism study the physical pass occurred in 5/9 loose-ball starts and 6/31 initially occupied "
        "starts. Keep the same prompt, existing controls, safe outlet geometry and follow-through. Show the opening "
        "only on a genuinely unowned ball last possessed by the opposition. Compare the unchanged incumbent and "
        "this policy on twenty new full medium seeds, independent of both previous comparisons. Require more "
        "clean wins or fewer goals conceded, no fewer wins or clean wins, no additional goals against and at least "
        "90% of baseline goals for. Confirm on twenty further seeds before official qualification."))
    for stage in SEEDS:
        best=run(stage,["usual","loose"],OUT,SEEDS,player)
        counts=Counter()
        for seed in SEEDS[stage]:
            g=load_match(OUT/stage/"loose"/f"match-{seed}.json")
            for r in g["decisions"]:
                tag=r.get("target_comparison",{})
                if tag.get("regain_outlet_timing")=="start":
                    assert r["state"]["possession"]==[-1,-1]
                    counts["offered"]+=1;counts["pass_chosen"]+=r["reply"]=="p"
        save(OUT/(stage+"-choices.json"),counts)
        if not best:
            return
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    path,score=qualification(OUT/"confirmation/loose","medium")
    save(OUT/"qualification.json",dict(path=str(path),result=score))
    if score["passed"] and twenty_clean_wins(score["scores"]):
        path,score=qualification(path,"hard");save(OUT/"hard-qualification.json",dict(path=str(path),result=score))


if __name__=="__main__":
    main()
