"""Test the three-way free-kick decision against the sprint player on paired full Hard games."""
from pathlib import Path

from choose_a_driven_free_kick import CONFIG,PREVIOUS
from compare_box_cover_on_the_sprint_player import compare
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from play_defensive_context_through_full_time import main as play,settings,study
from replay_box_entry_choices import fixtures


def main():
    name="driven-free-kicks"
    target=study(name)
    target.mkdir(exist_ok=True)
    groups=fixtures()
    old=read(PREVIOUS/"value-design.json")["fixtures"]
    old_seeds={int(Path(p).stem[6:]) for paths in old.values() for p in paths}
    new_seeds={int(p.stem[6:]) for group in ("public","archived") for p in groups[group]}
    check(old_seeds.isdisjoint(new_seeds),"Kick estimates use seeds from the current trial")
    frozen_json(target/"paired-plan.json",dict(code=signature(Path(__file__)),policy=settings(name),
        prior=signature(CONFIG),reference_matches=len(old_seeds),method="Start with the qualified-development sprint "
        "policy. Keep the usual lob unless the externally fitted estimator favors a driven long pass and an open "
        "short support and more tightly marked forward runner are visible. Give Inkling three delivery types and "
        "their historical estimates with each plan assigned every one-token number once, balancing menu order "
        "within each assignment. A majority changes the button. The first forty are exploratory following the "
        "two-button replay. Each side plays the entire match using its own observations. Compare wins, clean "
        "wins, goals both ways and paired goal difference versus both the sprint player and the original. "
        "Advance to sixty disjoint archived games only when both full-match gates pass."))
    for group,suffix in (("public",""),("archived","-archive")):
        key=name+suffix
        play(key)
        better=compare(group,"reassess-duel-speed"+suffix,key,"driven_restart_choices")
        if not better or not read(study(key)/"scorecard.json")["passed"]:
            break


if __name__=="__main__":
    main()
