"""Play the same Hard fixtures with a recipient decision during the ground-pass run-up."""
from pathlib import Path
from time import sleep

from aim_the_ground_restart_at_support import OUT as AIM
from compare_box_cover_on_the_sprint_player import compare
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,read,signature,verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play,settings,study
from replay_box_entry_choices import fixtures


NAME="choose-restart-receiver"


def against_numbered(paths):
    base="responding-free-kicks"
    while not (study(base)/"scorecard.json").is_file():
        sleep(10)
    results=[]
    for p in paths:
        seed=int(p.stem[6:])
        a,b=(read(study(n)/n/f"seed-{seed}.json")["records"][0] for n in (base,NAME))
        check(a["source_sha256"]==b["source_sha256"]==signature(p),"Different underlying fixture")
        g=verified_game(p.parent,seed)
        original="".join(row["reply"] for row in g["decisions"])
        left,right=(controls(r,original) for r in (a,b))
        first=next((t for t,(x,y) in enumerate(zip(left,right,strict=True)) if x!=y),None)
        if first is None:
            check(a["challenger"]==b["challenger"] and a.get("end")==b.get("end"),"Identical aim controls diverged")
        else:
            check(any(e["tick"]==first and e["original"]==left[first] and e["key"]==right[first]
                      for e in b["restart_aim_choices"]),"First change was not the new receiver decision")
        results.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],first_changed_frame=first))
    score=comparison(results)
    save(study(NAME)/"against-numbered-ground-pass.json",dict(**score,pairs=results))
    return score


def main():
    dest=study(NAME)
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(code=signature(Path(__file__)),conditions=settings(NAME),
        mechanical_test=signature(AIM/"design.json"),method="During a numbered ground free kick, give Inkling "
        "a new one-input choice during the run-up. It sees two receivers, their advancing distance, "
        "passing-lane clearance, projected marking and next onside pass. Agreeing across both label assignments "
        "selects an aim toward support. Returning to the ordinary input hands the kick back to the original "
        "policy. Each subsequent change of input needs its own model decision. The public trial is exploratory "
        "following an initial subset of mechanically aimed passes. Compare complete games to the sprint player "
        "and, on public, to the same ground-pass policy without receiver coaching. Require both public match "
        "comparisons and improved physical targeting in the completed mechanical test before advancing."))
    play(NAME)
    sprint_passed=compare("public","reassess-duel-speed",NAME,"restart_choices")
    direct=against_numbered(fixtures()["public"])
    while not (AIM/"public-result.json").is_file():
        sleep(5)
    mechanics=read(AIM/"public-result.json")["arms"]
    if (sprint_passed and direct["passed"] and read(dest/"scorecard.json")["passed"] and
        mechanics["hold"]["targeted_support"]>mechanics["live"]["targeted_support"]):
        archive=NAME+"-archive"
        play(archive)
        compare("archived","reassess-duel-speed-archive",archive,"restart_choices")


if __name__=="__main__":
    main()
