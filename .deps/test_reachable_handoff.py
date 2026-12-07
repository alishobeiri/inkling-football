"""Test limiting switches to a predicted nearby defender or covering midfielder."""
import json

from test_transition_handoff import ROOT, OUT, SCENARIO, SWITCH_RULES, MENU_SUFFIX, compare, settings
from player_context import system_prompt
from reachable_handoff import GUIDE, briefing


def config(mode):
    fs = settings("original")
    if mode != "original":
        model = ROOT/"runs/tinker-imitation/concession-risk/midfield-screen/switch-forecast/model.json"
        fs["defensive_switch"] = {}
        fs["reachable_handoff"] = dict(**json.loads(model.read_text()),mode=mode,
                                      system=system_prompt(12,SCENARIO,1,GUIDE)+"\n"+SWITCH_RULES+MENU_SUFFIX)
    return fs


if __name__ == "__main__":
    compare(OUT/"target-distance",dict(development=list(range(11193,11213)),confirmation=list(range(11213,11253))),
            ["original","reach","midfield"],config,briefing,
            "A model trained on earlier native switches predicts the next shirt. Offer a switch only with "
            "probability at least 0.72, an outfielder at least 2 m nearer the ball, and projected to pass within "
            "5 m of the carrier in 0.4 s. The midfield arm instead requires a midfielder within 9 m. "
            "Inkling is free to keep running in both arms.")
