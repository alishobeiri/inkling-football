"""Compare turning and passing back, crossing, and the combined possession prompt on paired matches."""
import sys
from compare_dribble_pursuit import ROOT, compare
from possession_routes import SYSTEM, briefing
from sampling_protocol import MENU_SUFFIX

OUT=ROOT/"runs/hard-development/possession-routes"
SEEDS={"development":{"hard":list(range(15265,15285)),"medium":list(range(15265,15275))},
       "confirmation":{"hard":list(range(15285,15325)),"medium":list(range(15285,15305))}}
ARMS={"usual":"Current passing policy",
      "recycle":"When straight and diagonal forward carries are blocked, offer turning back and a clear short pass to a safer teammate behind.",
      "cross":"Offer an inward aim and loft from the wing to a reachable onside runner; offer a shot on an open central receipt.",
      "combined":"Offer both the escape and wing delivery options as the position permits."}

if __name__=="__main__":
    compare(sys.argv[1],OUT,SEEDS,ARMS,"possession_routes",briefing,SYSTEM+MENU_SUFFIX)
