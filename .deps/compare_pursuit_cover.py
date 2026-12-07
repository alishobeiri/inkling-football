"""Test whether to change direction only with a wider defender or a second defender covering."""
import sys
from compare_dribble_pursuit import ROOT, compare
from pursuit_cover import briefing

OUT=ROOT/"runs/hard-development/pursuit-position"
SEEDS={"development":{"hard":list(range(15205,15225)),"medium":list(range(15205,15215))},
       "confirmation":{"hard":list(range(15225,15265)),"medium":list(range(15225,15245))}}
ARMS={"usual":"Current passing policy",
      "outside":"Offer the same lane-blocking turn only when @ is wider than the dribbler.",
      "covered":"Offer the same lane-blocking turn only with another outfielder goal-side of the dribbler within nine metres."}

if __name__=="__main__":
    compare(sys.argv[1],OUT,SEEDS,ARMS,"pursuit_cover",briefing)
