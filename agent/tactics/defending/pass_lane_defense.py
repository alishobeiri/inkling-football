"""Run and reconstruct both Inkling votes on covering a pass behind the pressing teammate."""
from pathlib import Path

from mark_the_pass_while_a_teammate_closes import COOLDOWN, WINDOW, reconsider as choose_cover, request
from match_store import digest


def runtime(config):
    names = ("mark_the_pass_while_a_teammate_closes","pass_lane_defense")
    hashes = {n:digest(Path(__file__).with_name(n+".py").read_text()) for n in names}
    expected = dict(coach=hashes[names[0]],active_ticks=WINDOW,cooldown_ticks=COOLDOWN)
    if config!=expected:
        raise ValueError("Pass-lane coaching differs from the frozen player profile")
    return hashes


def reconsider(game,index,original,choose):
    answers = []
    def vote(prompt):
        answer = choose(prompt)
        answers.append(answer)
        return answer
    selected = choose_cover(game,index,original,vote)
    if answers:
        event, = game.pop("lane_cover_choices")
        game["decisions"][index]["cover_pass_behind_presser"] = dict(event,answers=answers)
    return selected


def requests(record):
    pairs = []
    def recorded_vote(prompt):
        answer = record["answers"][len(pairs)]
        pairs.append((prompt,answer))
        return answer
    selected,votes = request(record,recorded_vote)
    if len(record["answers"])!=len(pairs) or votes!=record["votes"] or selected!=record["key"]:
        raise ValueError("Recorded pass-lane votes disagree with the applied native action")
    return pairs
