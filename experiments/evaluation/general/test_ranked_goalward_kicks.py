"""Repeat the goalward-kick replay comparison with the checkpoint resolving split votes."""
from pathlib import Path
import sys

from test_kicks_while_running_at_our_goal import PARENT, engine, main

OUT = PARENT / "ranked-goalward-kick-replays"

if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        engine(Path(sys.argv[2]), sys.argv[3], OUT, ranked=True)
    else:
        main(OUT, __file__, ranked=True)
