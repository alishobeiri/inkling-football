"""Compare two pass recipients from the last identical position in each Hard match."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from grade_free_kick_receivers import delivery
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check, read, signature, verified_game
from locate_first_goals_against_the_sprint_player import DELIBERATE
from match_store import save
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures
from shot_preparation import metres
from test_the_named_receiver_in_full_matches import NAME


BASE = "responding-free-kicks"
OUT = study(NAME) / "paired-receiver-value"


def after_pass(states, contacts, horizon):
    if len(states) <= horizon:
        return None
    initial = states[0]
    origin = metres(initial["ball"])[0]
    live = False
    progressed = shot = lost = False
    for tick in range(1, horizon + 1):
        s = states[tick]
        if s["score"] != initial["score"]:
            break
        if s["mode"] == "free_kick" and not live:
            continue
        if s["mode"] != "normal":
            break
        live = True
        side = s["possession"][0]
        if side == 1:
            lost = True
            break
        progressed |= side == 0 and metres(s["ball"])[0] >= origin + 8
    else:
        tick = horizon
    # Contact at transition tick-1 precedes its observed outcome at tick.
    shot = any(e["tick"] < tick and (e["team"], e["kind"], e["action"]) == (0, 0, 8)
               for e in contacts)
    final = states[horizon]["score"]
    return dict(progressed_8m=progressed, shot_in_move=shot, opponent_won_ball_in_move=lost,
                goals_for=final[0]-initial["score"][0], goals_against=final[1]-initial["score"][1])


def replay(env, raw, api, log, g, tape, start, keys, ids, rec):
    from football_loop import state
    states = [state(raw, g["view"], g["features"])]
    check(api.football_audit_open(bytes(log)) == 0, "Cannot observe the two receivers")
    try:
        for age, key in enumerate(tape[start:]):
            api.football_audit_step(age)
            raw = env.step(ids[keys[key]])[0][0]
            states.append(state(raw, g["view"], g["features"]))
    finally:
        api.football_audit_open(None)
    check(states[-1]["score"] == rec["challenger"] and
          state_hash(states[-1]) == (rec.get("end") or state_hash(g["final_state"])),
          "The continuation diverged from its full match")
    contacts = physical_log(log.read_text().splitlines())
    end = next((i for i,s in enumerate(states) if s["mode"] != "free_kick"), len(states))
    kick = next((e for e in contacts if e["tick"] < end and e["kind"] == 0 and e["action"] in DELIBERATE), None)
    first = delivery(states, contacts, kick, min(30, len(tape)-start)) if kick and kick["tick"] < 30 else None
    return dict(ground=bool(first and first["action"] == 4), target=first and first["target"],
                first_control=first and first["first_control"],
                secured_3s=first["secured"] if first and len(states)>30 else None,
                windows={str(h//10):after_pass(states, contacts, h) for h in (30,120,300)},
                final=states[-1]["score"])


def inspect(path):
    seed = int(path.stem[6:])
    files = [study(n)/n/f"seed-{seed}.json" for n in (BASE, NAME)]
    stamps = [signature(f) for f in files]
    dest = OUT / path.name
    if dest.exists():
        packet = read(dest)
        check(packet["sources"] == stamps, "Receiver comparison sources changed")
        return packet
    a, b = (read(f)["records"][0] for f in files)
    check(a["source_sha256"] == b["source_sha256"] == signature(path), "Different match source")
    g = verified_game(path.parent, seed)
    original = "".join(row["reply"] for row in g["decisions"])
    left, right = (controls(r, original) for r in (a,b))
    first = next((i for i,(x,y) in enumerate(zip(left,right,strict=True)) if x!=y), None)
    packet = dict(seed=seed, sources=stamps, first=first)
    if first is None:
        check(a["challenger"]==b["challenger"] and a.get("end")==b.get("end"), "Same inputs led to different matches")
    else:
        decision = next(e for e in b["restart_aim_choices"] if e["tick"]==first)
        start = decision["start"]
        check(start < first and left[start] == right[start] == "p" and decision["original"] == left[first]
              and decision["key"] == right[first], "Unmatched change of recipient")
        packet.update(start=start, forward=decision["forward"], outlet=decision["outlet"])
        api = observer()
        with simulator_slot(), TemporaryDirectory() as temp:
            env,keys,ids = setup(g,path)
            try:
                raw = env.reset()[0]
                for key in left[:start]:
                    raw = env.step(ids[keys[key]])[0][0]
                snap = env.get_state()
                for label,tape,r in (("usual",left,a),("selected",right,b)):
                    env.set_state(snap)
                    packet[label] = replay(env,raw,api,Path(temp)/"touches",g,tape,start,keys,ids,r)
            finally:
                env.close()
    save(dest,packet)
    return packet


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json", dict(code=signature(Path(__file__)),
        method="Compare the first input affected by the choice of recipient in each public Hard match. "
        "Both native branches share the same initial ground-pass request and preceding controls. "
        "Follow the actual subsequent Inkling controls through full time and verify both end states. "
        "Measure the target at contact, first control and secure possession, then eight metres of controlled "
        "progress and a physical shot before the first opposing control, stoppage or score. Count all goals "
        "over the next 3, 12 and 30 seconds separately, omitting censored windows from the denominator. "
        "Only the first changed restart per fixture supplies a matched comparison."))
    paths = list(fixtures()["public"])
    pending = list(paths)
    packets = []
    while pending:
        ready = [p for p in pending if all((study(n)/n/p.name.replace("match-","seed-")).exists() for n in (BASE,NAME))]
        if not ready:
            sleep(5)
            continue
        for p in ready:
            packets.append(inspect(p))
            pending.remove(p)
    changed = [p for p in packets if p["first"] is not None]
    totals = {}
    for label in ("usual","selected"):
        windows = {}
        for sec in ("3","12","30"):
            rows = [p[label]["windows"][sec] for p in changed if p[label]["windows"][sec] is not None]
            counts = Counter()
            for row in rows:
                counts.update(row)
            windows[sec] = dict(eligible=len(rows), **counts)
        totals[label] = dict(windows=windows, targeted_outlet=sum(p[label]["target"]==p["outlet"] for p in changed),
                             first_outlet=sum(p[label]["first_control"]==[0,p["outlet"]] for p in changed))
    result = dict(matches=len(packets), changed=len(changed), arms=totals)
    save(OUT/"results.json",result)
    print(result,flush=True)


if __name__ == "__main__":
    main()
