"""Test whether explicitly describing the keeper and the loft risk improves a goalward exit."""
from functools import partial
from pathlib import Path
import sys

from goalward_kick_context import choose_kick
from test_kicks_while_running_at_our_goal import PARENT, engine, main

OUT = PARENT / "goalward-loft-risk-replays"

if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3], OUT, ranked=True, select_kick=partial(choose_kick, describe_loft=True))
    else:
        main(OUT, __file__, ranked=True, loft=True)
