"""Compare native events on the extra defensive reads that changed a button."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from hard_evals import ROOT, check, read, signature
from hard_event_evals import inspect_case
from hard_event_metrics import compare
from match_store import save
from replay_contact_angles_on_fresh_hard_duels import folders as archived
from test_a_second_defender_read import OUT, TRIAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    groups = {"public": [TRIAL / f"screen-{i}" / "challenger" for i in (1, 2)],
              "separate": archived()["test"]}
    totals = read(OUT / "results.json")
    stamp = signature(OUT / "design.json")
    report = {}
    for phase, folders in groups.items():
        destination = OUT / "event-replays" / phase
        destination.mkdir(parents=True, exist_ok=True)
        games = {p.name: p for folder in folders for p in folder.glob("match-*.json")}
        jobs, selected = [], {}
        for source in sorted((OUT / phase).glob("seed-*.json")):
            for r in read(source)["records"]:
                choices = r["choices"]
                if choices["basic"] != choices["valued"] or choices["basic"] == choices["usual"]:
                    continue
                seed, tick = r["seed"], r["tick"]
                case_id = f"{phase}-{seed}-{tick}"
                case = dict(id=case_id, seed=seed, tick=tick, task="second defensive read", buttons=list(r["arms"]))
                record = dict(usual=choices["usual"], source=str(source.relative_to(ROOT)),
                              outcomes={k: arm["outcomes"] for k, arm in r["arms"].items()})
                jobs.append((case, record, games[f"match-{seed}.json"], destination, stamp))
                selected[case_id] = choices["basic"]
        check(len(jobs) == totals[phase]["changed"], "Missing a changed button")
        with ProcessPoolExecutor(args.workers) as pool:
            branches = sum(pool.map(inspect_case, jobs))
        pairs = []
        for case_id, chosen in selected.items():
            replay = read(destination / f"{case_id}.json")
            pairs.append(tuple(replay["buttons"][k]["metrics"] for k in (replay["usual"], chosen)))
        report[phase] = dict(all_positions=totals[phase]["positions"], branches=branches,
                             changed=compare(pairs), chosen_buttons=selected)
        save(OUT / "event-scorecard.json", report)
        print(phase, len(pairs), branches, flush=True)


if __name__ == "__main__":
    main()
