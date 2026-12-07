"""Check whether a direction after the ground-pass request actually selects the named outlet."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check, read, signature, verified_game
from locate_first_goals_against_the_sprint_player import DELIBERATE
from match_store import save
from play_the_receiver_after_a_ground_free_kick import OUT as LIVE
from replay_the_ground_restart import outcomes
from shot_preparation import metres
from tactical_context import direction
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT = LIVE / "aim-at-support"
WINDOW = 30


def aim(arm, age, s, event, key):
    if not age or arm == "live" or s["mode"] != "free_kick" or (arm == "tap" and age != 1):
        return key
    if s["active"] != event["taker"] or not s["ours_active"][event["outlet"]]:
        return key
    return direction(metres(s["ours"][event["outlet"]]), metres(s["ball"]))


def branch(env, api, log, game, start, keys, ids, event, arm):
    from football_loop import state
    future, tape = [], []
    s = start
    check(api.football_audit_open(bytes(log)) == 0, "Cannot record ground-pass aim")
    try:
        for age, original in enumerate(event["reacting"]["tape"][:WINDOW]):
            key = aim(arm, age, s, event, original)
            tape.append(key)
            api.football_audit_step(age)
            raw = env.step(ids[keys[key]])[0][0]
            s = state(raw, game["view"], game["features"])
            future.append(s)
    finally:
        api.football_audit_open(None)
    contacts = physical_log(log.read_text().splitlines())
    result = outcomes(start, future, contacts)
    contact = next((e for e in contacts if e["kind"] == 0 and e["action"] in DELIBERATE), None)
    result["contact_tick"] = contact["tick"] if result["kick"] is not None else None
    result["tape"] = "".join(tape)
    return result, future, contacts


def inspect(job):
    group, path = job
    source = LIVE / group / path.name.replace("match-", "seed-")
    dest = OUT / group / path.name
    stamp = signature(source)
    if dest.is_file():
        packet = read(dest)
        check(packet["source"] == stamp, "Responsive restart packet changed")
        return packet
    reference = read(source)
    seed = reference["seed"]
    events = {e["tick"]: e for e in reference["records"]}
    results = []
    if events:
        api = observer()
        from football_loop import state
        game = verified_game(path.parent, seed)
        trace = load(trace_path(group, path))
        with simulator_slot(), TemporaryDirectory() as temp:
            env, keys, ids = setup(game, path)
            log = Path(temp) / "touches"
            try:
                raw = env.reset()[0]
                for t in range(max(events) + 1):
                    if t in events:
                        start = state(raw, game["view"], game["features"])
                        check(start == trace["states"][t], "Wrong restart state")
                        e = dict(events[t], taker=start["active"])
                        snap = env.get_state()
                        arms = {}
                        for arm in ("live", "tap", "hold"):
                            env.set_state(snap)
                            first = branch(env, api, log, game, start, keys, ids, e, arm)
                            env.set_state(snap)
                            check(first == branch(env, api, log, game, start, keys, ids, e, arm),
                                  "Ground-pass aim did not reproduce")
                            arms[arm] = first[0]
                        check(all(arms["live"][k] == e["reacting"][k] for k in ("kick","target")),
                              "Live physical target did not reproduce")
                        results.append(dict(tick=t, taker=e["taker"], forward=e["forward"], outlet=e["outlet"], arms=arms))
                        env.set_state(snap)
                    raw = env.step(ids[keys[trace["tape"][t]]])[0][0]
            finally:
                env.close()
    packet = dict(seed=seed, source=stamp, records=results)
    save(dest, packet)
    return packet


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT / "design.json", dict(code=signature(Path(__file__)), source=signature(LIVE/"design.json"),
        method="Every eligible restart in the responding ground-pass drill. Keep the same initial pass. "
        "Compare the recorded subsequent buttons with a one-tick aim and with keeping aim toward the named "
        "nearby teammate while the same player takes the free kick. Verify all three native traces twice. "
        "Primary measure is whether the engine targets that shirt at physical kick contact. Three-second "
        "secure receptions are descriptive because later buttons are replayed from the live control."))
    for group, fixtures in read(TRACES/"design.json")["fixtures"].items():
        (OUT/group).mkdir(exist_ok=True)
        pending = [Path(p) for p in fixtures]
        packets = []
        with ProcessPoolExecutor(2) as pool:
            while pending:
                ready = [p for p in pending if (LIVE/group/p.name.replace("match-", "seed-")).is_file()]
                if not ready:
                    sleep(5)
                    continue
                packets.extend(pool.map(inspect, [(group, p) for p in ready]))
                pending = [p for p in pending if p not in ready]
        events = [e for p in packets for e in p["records"]]
        counts = {k: Counter() for k in ("live", "tap", "hold")}
        for e in events:
            for k, arm in e["arms"].items():
                counts[k].update(ground_kicks=arm["kick"] == 4, targeted_support=arm["target"] == e["outlet"],
                                 targeted_forward=arm["target"] == e["forward"], secured=arm["secured"],
                                 lost=arm["lost_before_secured"])
        result = dict(matches=len(packets), positions=len(events), arms=counts)
        save(OUT/(group+"-result.json"), result)
        print(group, result, flush=True)


if __name__ == "__main__":
    main()
