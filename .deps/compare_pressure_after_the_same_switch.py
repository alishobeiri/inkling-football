"""Compare live Hard matches against both the switch-only player and its incumbent."""
from collections import Counter
from pathlib import Path

from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from grade_first_input_after_trailing_handoff import OUT as DRILL
from hard_eval_metrics import comparison
from hard_evals import check, read, signature, verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play, settings, study
from replay_box_entry_choices import fixtures


def main():
    trial="pressure-after-handover"
    bare="handoff-trailing-marker"
    proof=read(DRILL/"public-result.json")
    check(proof["pressure_inputs_verified"]==proof["attempted_pressure_checks"]>0,"No verified first pressure")
    check(proof["arms"]["inkling"]["conceded"]<proof["arms"]["usual"]["conceded"] and
          proof["arms"]["inkling"]["secure_regains"]>=proof["arms"]["usual"]["secure_regains"],"First input missed the replay criteria")
    study(trial).mkdir(exist_ok=True)
    frozen_json(study(trial)/"paired-plan.json",dict(code=signature(Path(__file__)),switch=settings(bare),player=settings(trial),
        replay=signature(DRILL/"public-result.json"),method="Hold the switch trigger and prompt fixed. Verify the first "
        "different native button follows a switch on the same trajectory and new shirt. Play the rest of both matches "
        "with live Inkling choices. The new player can release pressure or keep it. Compare each candidate with both "
        "the switch-only player and the incumbent using the established full-match criteria."))
    for group,suffix in (("public",""),("archived","-archive")):
        original,challenger=bare+suffix,trial+suffix
        if not (study(original)/"scorecard.json").exists():
            play(original)
        play(challenger)
        pairs=[]
        counts=Counter()
        for path in fixtures()[group]:
            seed=int(path.stem[6:])
            a,b=(read(study(key)/key/f"seed-{seed}.json")["records"][0] for key in (original,challenger))
            check(a["source_sha256"]==b["source_sha256"]==signature(path),"Different paired kickoff")
            g=verified_game(path.parent,seed)
            source="".join(r["reply"] for r in g["decisions"])
            old,new=(controls(r,source) for r in (a,b))
            start=next((t for t,(x,y) in enumerate(zip(old,new,strict=True)) if x!=y),None)
            if start is not None:
                check(any(e["stage"]=="first" and e["tick"]==start and e["original"]==old[start] and e["choice"]==new[start]
                          and e["active"]!=e["previous"] for e in b["post_switch_actions"])
                      and old[start-1]==new[start-1]=="w","First different action did not follow the same switch")
            else:
                check(a["challenger"]==b["challenger"],"Identical paired match controls produced different scores")
            for e in b["post_switch_actions"]:
                counts[e["stage"]]+=1
                if e["stage"]=="first" and e["choice"]=="c":
                    counts["pressed_on_first_input"]+=1
                    counts["native_pressure_verified"]+=int(e["pressure_after"])
                if e["stage"]=="review" and e["choice"]=="C":
                    counts["released"]+=1
            pairs.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],first_changed_frame=start))
        card=comparison(pairs)
        save(study(challenger)/"against-switch-only.json",dict(**card,actions=counts,pairs=pairs))
        print(group,card["totals"],counts,card["passed"],flush=True)
        if not card["passed"] or not read(study(challenger)/"scorecard.json")["passed"]:
            break


if __name__=="__main__":
    main()
