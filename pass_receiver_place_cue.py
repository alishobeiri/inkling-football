"""Add the carrier's and target's roles and locations to a live pass-or-carry decision."""
from player_pass_value import place
from sampling_protocol import DELIBERATION, MENU_SUFFIX


SYSTEM = ("You control @. We attack the right goal and want to score while protecting our lead. "
          "Choose whether to carry for another touch or pass now. Consider the risk of a turnover here, "
          "where the pass would leave the receiver, and whether there is time to improve the passing angle. "
          "Choose one shown button." + DELIBERATION + MENU_SUFFIX)


def describe(rows, i, text, tag):
    state = rows[i]["state"]
    origin = rows[tag["start"]]["target_comparison"] if "start" in tag else tag
    receiver = origin["receiver"]
    carrier = state["active"]
    if tag["space_before_pass"] == "follow":
        # The original target can change as players move. Only describe the carrier on later ticks.
        return f"@ #{carrier} ({place(state,carrier)}). " + text
    return (f"@ #{carrier} ({place(state,carrier)}). Likely receiver #{receiver} in 0.6 seconds "
            f"({place(state,receiver,projected_receiver=True)}). " + text)
