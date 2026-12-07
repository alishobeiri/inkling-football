"""Test one extra defensive decision from kickoff against the selected Hard player."""
from shutil import copyfile

from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import CACHE, TRIALS, check, first_difference, identity, read, run, verified_game
from match_store import save
from study_second_defender import LEDGER


PARENT = TRIALS / "defender-trailing-ball-v1"
OUT = TRIALS / "trailing-defender-second-read-v1"


def setup():
    OUT.mkdir(exist_ok=True)
    parent = read(PARENT / "scorecard.json")
    check("confirmation" in parent["stages"], "Await the preceding trial's independent confirmation")
    selected = LEDGER / read(LEDGER / "selection.json")["player"]
    arm = "challenger" if parent["stages"]["confirmation"]["passed"] else "current"
    baseline = PARENT / "players" / arm
    check(identity(baseline) == identity(selected), "The selected player differs from the expected comparator")
    replay = PARENT / "second-defensive-read"
    check(read(replay / "decision.json")["advance"], "Second read failed its replay screen")
    audit = read(replay / "live-schedule-check.json")
    check(audit["complete_fixtures"] == 40 and audit["verified_hosted_followups"] ==
          read(replay / "results.json")["public"]["positions"], "Incomplete schedule check")
    player = OUT / "players" / "challenger"
    player.mkdir(parents=True, exist_ok=True)
    original = PARENT / "players" / "challenger"
    settings = read(original / "features.json")
    settings["unranked_defender_options"]["second_read_after"] = 16
    frozen_json(player / "features.json", settings)
    for name in ("tactics.txt", "sampler-checkpoint.txt"):
        if not (player / name).exists():
            copyfile(original / name, player / name)
        check((player / name).read_bytes() == (original / name).read_bytes(), "Changed weights or tactics")
    # These are the identical public incumbent fixtures. The normal runner checks
    # their settings and trace hashes on entry. Fresh stages play both sides.
    for i in (1, 2):
        src, dest = PARENT / f"screen-{i}" / arm, OUT / f"screen-{i}" / "current"
        dest.mkdir(exist_ok=True, parents=True)
        stored_prompt = dest / "player.txt"
        if not stored_prompt.exists():
            copyfile(src / stored_prompt.name, stored_prompt)
        check(stored_prompt.read_bytes() == (src / "player.txt").read_bytes(), "Stored match prompt changed")
        for path in src.glob("match-*.json"):
            target = dest / path.name
            if not target.exists():
                target.symlink_to(path)
        proof = dest / "verified-decisions.json"
        if not proof.exists():
            copyfile(src / proof.name, proof)
    return baseline, player


def compare_with_single_read():
    pairs = []
    for i, seeds in enumerate(read(OUT / "design.json")["screen"], 1):
        for seed in seeds:
            a = verified_game(PARENT / f"screen-{i}" / "challenger", seed)
            b = verified_game(OUT / f"screen-{i}" / "challenger", seed)
            pairs.append(dict(seed=seed, current=a["score"], challenger=b["score"],
                              first_changed_frame=first_difference(a, b)))
    save(OUT / "one-vs-two-reads.json", comparison(pairs))


if __name__ == "__main__":
    sources = setup()
    if not (OUT / "quick.json").exists():
        q = run(OUT, sources, "quick", CACHE)
        print("Eight public fixtures", q["stages"]["screen"]["totals"], flush=True)
    card = OUT / "scorecard.json"
    report = read(card) if card.exists() else run(OUT, sources, "screen", CACHE)
    print("Public forty", report["stages"]["screen"]["totals"], flush=True)
    compare_with_single_read()
    if (report["verdict"] == "await fresh paired confirmation" or
            (report["verdict"] == "qualified improvement" and report["reliability"] is None)):
        report = run(OUT, sources, "reliability", CACHE)
    print(report["verdict"], flush=True)
