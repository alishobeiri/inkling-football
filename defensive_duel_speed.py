"""Record and reconstruct Inkling's optional sprint review during a defensive duel."""
from pathlib import Path

from brake_before_the_shot import SYSTEM as RELEASE
from match_store import digest
from outlet_pass_intent import pair
from reassess_speed_after_braking import DELAY, SYSTEM as RESUME, reconsider as choose_speed


SYSTEMS = {"release": RELEASE, "resume": RESUME}


def runtime(config):
    modules = ("brake_before_the_shot", "reassess_speed_after_braking", "hard_event_metrics", "defensive_duel_speed")
    hashes = {name:digest(Path(__file__).with_name(name+".py").read_text()) for name in modules}
    expected = dict(coach=hashes["brake_before_the_shot"],follow=hashes["reassess_speed_after_braking"],delay=DELAY)
    if config != expected:
        raise ValueError("Defensive sprint coaching differs from the frozen player profile")
    return hashes


def reconsider(game, index, original, choose):
    row = game["decisions"][index]
    def record(prompt):
        system = prompt[0]["content"]
        stage = next(name for name,value in SYSTEMS.items() if value == system)
        row["reassess_duel_speed"] = dict(stage=stage, original=original, observation=prompt[1]["content"])
        return choose(prompt)
    return choose_speed(game,index,original,record)


def messages(game,index):
    record = game["decisions"][index]["reassess_duel_speed"]
    return pair(SYSTEMS[record["stage"]],record["observation"])
