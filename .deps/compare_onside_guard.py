"""Test a receiver-specific offside action mask on paired full matches."""
import sys
from compare_dribble_pursuit import ROOT, compare
from offside_guard import SYSTEM, briefing

OUT = ROOT / "runs/hard-development/onside-at-kick"
SEEDS = {"development": {"hard": list(range(15865,15885)), "medium": list(range(15865,15875))},
         "confirmation": {"hard": list(range(15885,15925)), "medium": list(range(15885,15905))}}
ARMS = {"usual": "Frozen passing player", "guard": "Screen every displayed pass against its own estimated receiver before decoding."}

if __name__ == "__main__":
    compare(sys.argv[1], OUT, SEEDS, ARMS, "offside_guard", briefing, SYSTEM)
    if sys.argv[1] != "design":
        from compare_referee_offsides import review
        review(OUT,sys.argv[1])
