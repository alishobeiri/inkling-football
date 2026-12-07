"""Qualify the existing numbered restart prompt using the receiver's actual responsive play."""
from collections import Counter
from pathlib import Path
from time import sleep

from balance_the_free_kick_labels import OUT as LABELS
from compare_box_cover_on_the_sprint_player import compare
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from match_store import save
from play_defensive_context_through_full_time import main as play,settings,study
from play_the_receiver_after_a_ground_free_kick import OUT as LIVE
from trace_the_sprint_players_matches import OUT as TRACES


OUT=LIVE/"numbered-plan-qualification"


def grade(group,paths):
    while not (LIVE/(group+"-result.json")).exists() or not (LABELS/(group+"-result.json")).exists():
        sleep(5)
    answers=read(LABELS/(group+"-choices.json"))
    picks={(e["seed"],e["tick"]):e["key"] for e in answers}
    check(len(picks)==len(answers),"Duplicate numbered restart")
    changed=set()
    arms={k:Counter() for k in ("usual","selected")}
    for p in paths:
        packet=read(LIVE/group/p.name.replace("match-","seed-"))
        for e in packet["records"]:
            key=picks.pop((e["seed"],e["tick"]))
            check(key in ("p","h"),"Unknown numbered restart")
            if key=="p":
                changed.add(e["seed"])
            for name,k in (("usual","usual"),("selected","reacting" if key=="p" else "usual")):
                arm=e[k]
                arms[name].update(kicked=int(arm["kick"] is not None),**{i:arm[i] for i in (
                    "scored","conceded","secured","lost_before_secured")})
    check(not picks,"Different positions in the label and responsive experiments")
    a,b=arms["usual"],arms["selected"]
    passed=(len(changed)>=3 and b["kicked"]>=a["kicked"] and b["secured"]>=a["secured"] and
            b["lost_before_secured"]<a["lost_before_secured"] and b["scored"]>=a["scored"] and b["conceded"]<=a["conceded"])
    result=dict(matches=len(paths),positions=len(answers),changed_matches=len(changed),arms=arms,passed=passed)
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),label_policy=settings("numbered-free-kicks"),
        reacting=signature(LIVE/"design.json"),labels=signature(LABELS/"design.json"),method="Reuse the frozen "
        "numbered prompt and both label assignments. Independent grading rule based on actually reacting "
        "continuations, written after observing the public fixed-follow-up results and an initial subset of "
        "reacting public traces. Require fewer losses before secure control with no loss of physical kicks, "
        "secure receptions, goals for or defensive results. A public pass advances to the full forty matched "
        "games. Require that match gate and the same replay gate on the separate sixty before playing the full "
        "archive. The earlier fixed-follow-up verdict remains recorded."))
    public_pass=False
    for group,suffix in (("public",""),("archived","-archive")):
        paths=[Path(p) for p in read(TRACES/"design.json")["fixtures"][group]]
        passed=grade(group,paths)
        if not passed or group=="archived" and not public_pass:
            continue
        key="responding-free-kicks"+suffix
        play(key)
        better=compare(group,"reassess-duel-speed"+suffix,key,"numbered_kick_choices")
        if group=="public":
            public_pass=better and read(study(key)/"scorecard.json")["passed"]


if __name__=="__main__":
    main()
