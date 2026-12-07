"""Give Inkling one follow-up defensive decision inside the original prompt interval."""
from outlet_pass_intent import pair
from unranked_defender_options import menu


TAG = "unranked_defender_options"


def scheduled_read(rows, tick, cfg):
    """Return whether a read is due and which earlier read it follows, if any."""
    if tick % cfg["interval"]:
        return False, None
    for previous in range(tick - 1, max(-1, tick - cfg["cooldown"]), -1):
        event = rows[previous].get(TAG)
        if event:
            if "followup_to" in event:
                # The follow-up has been used. The next ordinary read stays anchored
                # to the first prompt, even if the second one was much later.
                return tick - event["followup_to"] >= cfg["cooldown"], None
            return tick - previous >= cfg["second_read_after"], previous
    return True, None


def reconsider(game, tick, original, choose):
    cfg = game["features"][TAG]
    rows = game["decisions"]
    due, anchor = scheduled_read(rows, tick, cfg)
    if not due:
        return original
    state = rows[tick]["state"]
    if cfg["only_when_trailing_ball"] and state["ours"][state["active"]][0] <= state["ball"][0]:
        return original
    offered = menu(game, tick, original)
    if not offered:
        return original
    texts, event = offered
    votes = [choose(pair(cfg["system"], text)) for text in texts]
    assert len(votes) == 2 and all(v in event["options"] for v in votes)
    event = dict(event, votes=votes)
    if anchor is not None:
        event["followup_to"] = anchor
    rows[tick][TAG] = event
    return votes[0] if votes[0] == votes[1] else original
