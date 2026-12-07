"""Apply the live open-play availability rules to the restart menu and check recorded matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from action_availability import held_buttons, inactive_buttons
from match_analysis import score_totals
from match_store import load_match, save
from player_context import messages_at
from test_action_availability import BUTTON
from test_concession_briefings import briefing, simulate


def check_match(path):
    game = load_match(path)
    _, answers = briefing("players-top20")
    filtered = dict(game, features=dict(game["features"], action_availability="duplicate_only"))
    counts = Counter()
    for i, row in enumerate(game["decisions"]):
        state = row["state"]
        if state["mode"] == "normal":
            continue
        counts["restarts"] += 1
        unavailable = inactive_buttons(state)
        equivalent = {"5", *held_buttons(state)}
        for label, policy in (("original", game), ("filtered", filtered)):
            system, message = messages_at(policy, i)
            options = BUTTON.findall(message["content"])
            assert len(options) == 2
            chosen = answers[system["content"]][message["content"]]
            assert chosen in options
            counts[f"{label}_inactive_offered"] += bool(unavailable.intersection(options))
            counts[f"{label}_same_effect_offered"] += all(k in equivalent for k in options)
            if label == "original":
                assert chosen == row["reply"]
            else:
                assert unavailable.isdisjoint(options) and not all(k in equivalent for k in options)
                counts["changed_selections"] += chosen != row["reply"]
    score = game["score"]
    if counts["changed_selections"]:
        # A changed input can change subsequent states. Play the entire new trajectory.
        score = simulate(game["seed"], filtered, answers, messages_at, history_steps=7)
    return dict(seed=game["seed"], counts=counts, original=game["score"], filtered=score)


def main(folder):
    output = ROOT / "runs/tinker-imitation/concession-risk/effective-play/available-restarts"
    policy = output / "policy"
    policy.mkdir(parents=True, exist_ok=True)
    settings = json.loads((folder / "features.json").read_text())
    assert settings["effective_play"]["scope"] == "all"
    settings["action_availability"] = "duplicate_only"
    save(policy / "features.json", settings)
    for name in ("tactics.txt", "sampler-checkpoint.txt"):
        shutil.copyfile(folder / name, policy / name)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(check_match, sorted(folder.glob("match-*.json"))))
    counts = sum((Counter(r["counts"]) for r in results), Counter())
    report = dict(source=str(folder.resolve()), matches=len(results), counts=counts, games=results,
                  original=score_totals([r["original"] for r in results]),
                  filtered=score_totals([r["filtered"] for r in results]))
    save(output / "audit.json", report)
    print(report["counts"], report["original"], report["filtered"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
