"""Evaluate previously frozen first-touch policies on another shared hard fixture set."""
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, play
from test_receipt_outlet_matches import STUDY, player
from test_nil_nil_outlet import prepare


OUT = STUDY / "replication"
SEEDS = list(range(18925, 18945))


def run(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    frozen_json(OUT / "design.json", dict(
        seeds=SEEDS, opponent="hard", reference="usual",
        rule="Test the learned offer filter that passed the first forty matches. Also replicate any other "
             "previously frozen policy that independently passes its forty-match gate. Choose a replacement only "
             "if the fresh twenty have no more conceded, no fewer wins or clean wins, and a higher goal difference "
             "or more clean wins. Across all sixty retain at least 95 percent of incumbent goals. Prefer the larger "
             "paired gain in goal difference on the shared replication when more than one qualifies."
    ))
    frozen = prepare(mode.removeprefix("nil-")) if mode.startswith("nil-") else player(mode)
    folder = OUT / "fresh" / mode
    result = play(folder, "hard", "usual", SEEDS, "frozen", None, None, None, frozen)
    print(mode, {k: result[k] for k in ("wins", "draws", "losses", "goals_for", "goals_against", "clean_wins")}, flush=True)
    subprocess.run([str(ROOT / ".football/bin/python"), str(ROOT / ".deps/play_hard_defense_rl.py"),
                    "--verify", str(folder)], check=True)


if __name__ == "__main__":
    run(sys.argv[1])
