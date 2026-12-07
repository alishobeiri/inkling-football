"""Apply score- and time-dependent coaching to the same single-key football decisions."""
from match_context import report as standard_report
from possession_context import report as possession_report


def report(state, config):
    us,them=state["score"]
    phase="ahead" if us>them else "behind" if us<them else "level_late" if state["steps_left"]<=config["late_steps_left"] else "level_early"
    features = config["phases"][phase]
    text=(possession_report if "attack" in features else standard_report)(state,features)
    coach = config.get("coaching",{}).get(phase)
    if coach and state["possession"] == [0,state["active"]]:
        clock = "later" if state["steps_left"]<=config["late_steps_left"] else "earlier"
        score = "leading" if us>them else "trailing" if us<them else "level"
        text += f"\nScore {score}, {clock} in match. {coach}"
    return text
