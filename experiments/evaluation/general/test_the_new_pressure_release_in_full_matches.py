"""Keep the same initial press and test an explicit decision about when its job is done."""
from pathlib import Path

from compare_box_cover_on_the_sprint_player import compare
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check, read, signature, verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play, settings, study
from replay_box_entry_choices import fixtures
from reuse_identical_full_football_matches import install_absent


BASE = "press-in-reach"
NAME = "review-the-press-target"


def prepare_control(paths):
    dest = study(NAME)/NAME
    dest.mkdir(exist_ok=True)
    absent = []
    for p in paths:
        seed = int(p.stem[6:])
        source = study(BASE)/BASE/f"seed-{seed}.json"
        r = read(source)["records"][0]
        check(r["source_sha256"]==signature(p) and r["decisions"]==3001, "Different pressure fixture")
        if not any(e["stage"]=="review" for e in r["unopposed_run_choices"]):
            absent.append((seed,source))
    # Rerun one independently and compare its inputs below. Every other case with zero
    # reviews has identical controls by construction, including its initial pressure decision.
    ordered = sorted(absent)
    for seed,source in ordered[1:]:
        record = read(source)["records"][0]
        install_absent(dest/f"seed-{seed}.json",dict(record,press_release_reviews=[]))
    return [seed for seed,_ in ordered]


def compare_reviews(paths, no_review):
    pairs = []
    durations = {"old":[], "new":[]}
    for p in paths:
        seed = int(p.stem[6:])
        a,b = (read(study(n)/n/f"seed-{seed}.json")["records"][0] for n in (BASE,NAME))
        check(a["source_sha256"]==b["source_sha256"]==signature(p),"Different kickoff")
        g = verified_game(p.parent,seed)
        source = "".join(row["reply"] for row in g["decisions"])
        left,right = (controls(r,source) for r in (a,b))
        first = next((t for t,(x,y) in enumerate(zip(left,right,strict=True)) if x!=y),None)
        if first is None:
            check(a["challenger"]==b["challenger"] and a.get("end")==b.get("end"),"Identical controls diverged")
        else:
            check(seed not in no_review and any(e["tick"]==first and e["original"]==left[first]
                  and e["key"]==right[first] for e in b["press_release_reviews"]),
                  "First difference was not the scheduled release review")
        if seed in no_review:
            check(not b["press_release_reviews"],"New release review on a no-review fixture")
        for label,r in (("old",a),("new",b)):
            start = None
            for e in r["unopposed_run_choices"]:
                if e["stage"]=="first" and e["key"] in ("c","b"):
                    start=e["tick"]
                elif start is not None and e["stage"]=="review" and e["key"] in ("C","B"):
                    durations[label].append(e["tick"]-start)
                    start=None
        pairs.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],first_changed_frame=first))
    result = comparison(pairs)
    save(study(NAME)/"against-previous-release.json",dict(**result,pairs=pairs,
         verified_release_durations_in_ticks=durations,no_review_seeds=no_review,
         native_control=no_review[0] if no_review else None))
    return result["passed"]


def main():
    prior = read(study(BASE)/"against-sprint-player.json")
    check(not prior["passed"] and not prior["checks"]["protect_goal_difference"],"Expected completed pressure trial")
    dest = study(NAME)
    dest.mkdir(exist_ok=True)
    frozen_json(dest/"paired-plan.json",dict(code=signature(Path(__file__)),source=signature(study(BASE)/"against-sprint-player.json"),
        policy=settings(NAME),method="On every original release review tell Inkling where the initial carrier and "
        "ball threat have gone. Ask whether to maintain or end the press under both label assignments. "
        "Use the original release decision when the two votes disagree. Keep the same opening trigger, native "
        "button, sticky pressure, opportunity timings and concurrent control costs. Compare against the "
        "previous release decision and sprint player on the same 40 full Hard games. A match without a review "
        "has identical inputs. Independently play one such control. Advance to 60 separate Hard games only "
        "if both direct comparisons and the full fixture scorecard pass."))
    paths = fixtures()["public"]
    no_review = prepare_control(paths)
    play(NAME)
    review_passed = compare_reviews(paths,no_review)
    sprint_passed = compare("public","reassess-duel-speed",NAME,"unopposed_run_choices")
    if review_passed and sprint_passed and read(dest/"scorecard.json")["passed"]:
        play(NAME+"-archive")
        compare("archived","reassess-duel-speed-archive",NAME+"-archive","unopposed_run_choices")


if __name__=="__main__":
    main()
