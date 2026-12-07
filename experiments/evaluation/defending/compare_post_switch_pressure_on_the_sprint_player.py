"""Test the frozen switch and first-pressure decision on the speed-reassessment player."""
from pathlib import Path

from compare_box_cover_on_the_sprint_player import compare
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,read,signature,verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play,settings,study
from press_after_the_verified_handover import reconsider as handoff
from reassess_speed_after_braking import reconsider as speed
from replay_box_entry_choices import fixtures


def reconsider(game,t,usual,choose):
    movement=speed(game,t,usual,choose)
    chosen=handoff(game,t,movement,choose)
    if movement!=chosen:
        game.setdefault("added_to_sprint",[]).append(dict(tick=t,original=movement,key=chosen))
    return chosen


def main():
    parent=study("pressure-after-handover")
    result=read(parent/"against-switch-only.json")
    old,new=(result["totals"][k] for k in ("current","challenger"))
    check(result["actions"]["native_pressure_verified"]>0 and old["clean_wins"]<new["clean_wins"] and
          old["goals_against"]>new["goals_against"],"No demonstrated clean-sheet gain after the same switch")
    dest=study("sprint-and-post-switch-pressure")
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(player=settings("sprint-and-post-switch-pressure"),
        pressure_comparison=signature(parent/"against-switch-only.json"),code=signature(Path(__file__)),
        method="Retain the switch trigger, first pressure prompt and subsequent pressure reviews. Start with "
        "the sprint player's chosen movement at each tick. Compare every full fixture against the sprint player "
        "and original incumbent. On public seeds also report the pressure player without sprint reassessment. "
        "Advance to the separate archive only if the established full-match checks pass against both the sprint "
        "player and original incumbent."))
    for group,suffix in (("public",""),("archived","-archive")):
        policy="sprint-and-post-switch-pressure"+suffix
        play(policy)
        better=compare(group,"reassess-duel-speed"+suffix,policy,"added_to_sprint")
        if group=="public":
            pairs=[]
            paths={int(p.stem[6:]):p for p in fixtures()[group]}
            for g in read(study(policy)/"against-sprint-player.json")["pairs"]:
                seed=g["seed"]
                a,b=(read(study(pol)/pol/f"seed-{seed}.json")["records"][0] for pol in ("pressure-after-handover",policy))
                check(a["source_sha256"]==b["source_sha256"] and a["current"]==b["current"],"Different kickoff")
                # Both store the identical original prefix implicitly and all buttons after divergence explicitly.
                path=paths[seed]
                base="".join(row["reply"] for row in verified_game(path.parent,seed)["decisions"])
                left,right=controls(a,base),controls(b,base)
                first=next((i for i,(x,y) in enumerate(zip(left,right,strict=True)) if x!=y),None)
                if first is None:
                    check(a["challenger"]==b["challenger"],"Identical native buttons diverged")
                pairs.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],first_changed_frame=first))
            save(dest/"against-pressure-player.json",dict(**comparison(pairs),pairs=pairs))
        if not better or not read(study(policy)/"scorecard.json")["passed"]:
            break


if __name__=="__main__":
    main()
