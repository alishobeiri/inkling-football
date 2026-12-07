"""Check the extra-read schedule and archived hosted replies against complete original matches."""
import sqlite3
from collections import Counter

from hard_evals import CACHE, TRIALS, check, read, verified_game
from match_store import save
from sampling_protocol import defense_sampler, policy_id
from second_defender_read import TAG, scheduled_read
from unranked_defender_options import menu


PARENT = TRIALS / "defender-trailing-ball-v1"
SOURCE = PARENT / "second-defensive-read"


def main():
    totals = Counter()
    with sqlite3.connect(f"file:{CACHE}?mode=ro", uri=True) as db:
        for i, seeds in enumerate(read(PARENT / "design.json")["screen"], 1):
            folder = PARENT / f"screen-{i}" / "challenger"
            for seed in seeds:
                game = verified_game(folder, seed)
                cfg = dict(game["features"][TAG], second_read_after=16)
                policy = policy_id(defense_sampler(game["features"], cfg["system"],
                                   (folder / "sampler-checkpoint.txt").read_text().strip()), cfg["system"])
                selected = {r["tick"]: r["choices"] for r in read(SOURCE / "public" / f"seed-{seed}.json")["records"]}
                observed = set()
                for tick in range(0, len(game["decisions"]), cfg["interval"]):
                    row = game["decisions"][tick]
                    original = row.pop(TAG, None)
                    due, anchor = scheduled_read(game["decisions"], tick, cfg)
                    state = row["state"]
                    trailing = state["ours"][state["active"]][0] > state["ball"][0]
                    usual = original["original"] if original else row["reply"]
                    offer = menu(game, tick, usual) if due and trailing else None
                    check(bool(original) == bool(offer and anchor is None), "Original defensive schedule changed")
                    if original:
                        row[TAG] = original
                        totals["ordinary_prompts"] += 1
                    elif offer:
                        row[TAG] = {"followup_to": anchor}
                        totals["eligible_followups"] += 1
                    if tick in selected:
                        check(offer and anchor is not None, "Sampled replay did not trigger a follow-up")
                        votes = []
                        for text in offer[0]:
                            answer = db.execute("SELECT json_extract(result, '$.key') FROM decisions "
                                                "WHERE policy=? AND observation=?", (policy, text)).fetchone()
                            check(answer, "Missing original hosted answer")
                            votes.append(answer[0])
                        choices = selected[tick]
                        check(votes == [choices["basic"], choices["valued"]], "Different hosted answers")
                        observed.add(tick)
                check(observed == selected.keys(), "Missed a sampled replay")
                totals["verified_hosted_followups"] += len(observed)
                totals["complete_fixtures"] += 1
    save(SOURCE / "live-schedule-check.json", totals)
    print(totals)


if __name__ == "__main__":
    main()
