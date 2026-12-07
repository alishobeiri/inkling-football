"""Separate the onrushing keeper's outlet from a lob targeting a keeper in front of our goal."""
import sys
from compare_dribble_pursuit import ROOT,compare
from backward_loft import SYSTEM,briefing

OUT=ROOT/"runs/hard-development/keeper-loft-target"
SEEDS={"development":{"hard":list(range(15805,15825)),"medium":list(range(15805,15815))},
       "confirmation":{"hard":list(range(15825,15865)),"medium":list(range(15825,15845))}}
ARMS={"usual":"Frozen incumbent","to_keeper":"Only challenge a recommended outfield loft when its projected recipient is the keeper directly in front of our goal.",
      "keeper_only":"Only challenge a recommended goalkeeper loft when an attacker can reach the keeper during the kick.",
      "both_keepers":"Use the two keeper situations together."}

if __name__=="__main__":compare(sys.argv[1],OUT,SEEDS,ARMS,"backward_loft",briefing,SYSTEM)
