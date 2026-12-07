"""Verify the extra sprint decision and compare full matches from identical kickoffs."""
import argparse
from statistics import median

from compare_challenge_followthrough import controls
from hard_eval_metrics import comparison
from hard_evals import TRIALS, check, read, signature, verified_game
from match_store import save
from play_defensive_context_through_full_time import study
from reassess_speed_after_braking import DELAY
from short_pass_projection import UNIT


def main(available=False):
    initial, follow = "brake-at-duel", "reassess-duel-speed"
    reference = TRIALS/"defender-trailing-ball-v1"
    plan = read(reference/"design.json")["screen"]
    check(all(read(study(p)/"design.json")["fixtures"] == plan for p in (initial,follow)), "Different fixtures")
    pairs = []
    seconds = []
    for i, block in enumerate(plan, 1):
        folder = reference/f"screen-{i}/current"
        for seed in block:
            files = [study(p)/p/f"seed-{seed}.json" for p in (initial, follow)]
            if available and not all(path.is_file() for path in files):
                continue
            a,b = (read(path)["records"][0] for path in files)
            g = verified_game(folder,seed)
            check(a["source_sha256"] == b["source_sha256"] == signature(folder/f"match-{seed}.json")
                  and a["current"] == b["current"] == g["score"], "Different reference match")
            check(a["first_changed_frame"] == b["first_changed_frame"] and a["changes"][:1] == b["changes"][:1],
                  "Different opening choice")
            tape = "".join(r["reply"] for r in g["decisions"])
            first, second = controls(a,tape), controls(b,tape)
            diff = next((j for j,(x,y) in enumerate(zip(first,second,strict=True)) if x != y), None)
            if diff is None:
                check(a.get("end") == b.get("end") and a["challenger"] == b["challenger"], "Same controls changed match")
            else:
                check(first[diff] in UNIT and second[diff] == "r" and any(
                    m["tick"] == diff-DELAY and m["key"] == "R" for m in a["changes"]),
                    "First divergence is not a resprint following an identical release")
                next_request = first.find("r",diff)
                if next_request >= 0:
                    seconds.append((next_request-diff+DELAY)/10)
            pairs.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],first_changed_frame=diff))
    check(bool(pairs), "No common completed fixtures")
    card = comparison(pairs)
    result = dict(**card, pairs=pairs, resumed_later=len(seconds),
                  median_delay_to_next_sprint_request_without_prompt=median(seconds) if seconds else None)
    if len(pairs) == sum(map(len,plan)):
        save(study(follow)/"against-single-release.json", result)
    print(len(pairs), "paired matches,", card["changed_matches"], "different after resprint.", card["totals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="Verify finished pairs without publishing partial totals")
    main(parser.parse_args().available)
