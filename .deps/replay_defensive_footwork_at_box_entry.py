"""Compare the available directions and standard defensive controls from identical GRF states."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from action_availability import inactive_buttons
from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import inside, opening
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import WINDOW, metrics
from hard_evals import check, read, signature, verified_game
from match_store import save
from player_context import ACTION_KEYS
from replay_box_entry_choices import OUT as PAIRS, fixtures
from shot_preparation import metres


OUT = PAIRS/"defensive-footwork"


def buttons(s, usual):
    unavailable = inactive_buttons(s) | {"p","l","h","s","d"}
    return list(dict.fromkeys([usual,*(k for k in ACTION_KEYS if k not in unavailable)]))


def outcome(s, future):
    box_ticks = 0
    for z in future:
        if z["score"]!=s["score"] or z["mode"]!="normal" or z["possession"][0]==0:
            break
        box_ticks += z["possession"][0]==1 and inside(metres(z["ball"]))
    return dict(**metrics(s,future),box_ticks=box_ticks,
                penalty=any(z["mode"]=="penalty" and z["ball"][0]<0 for z in future))


def replay(job):
    from football_loop import state
    group,path = job
    dest = OUT/group/path.name
    game_hash = signature(path)
    if dest.exists():
        check(read(dest)["source"]==game_hash,"Footwork replay belongs to a different match")
        return
    game = verified_game(path.parent,int(path.stem[6:]))
    rows = game["decisions"]
    states = [r["state"] for r in rows]+[game["final_state"]]
    prior = read(PAIRS/group/path.name)
    check(prior["hashes"]["match"]==game_hash,"Different box-entry source")
    entries = {e["tick"]:e for e in prior["events"]}
    memory = {}
    check(list(entries)==[t for t,row in enumerate(rows[:len(rows)-WINDOW+1]) if opening(memory,t,row["state"])],
          "Different online box-entry alerts")
    events = []
    if entries:
        with simulator_slot():
            env,keys,ids = setup(game,path)
            try:
                raw = env.reset()[0]
                for t in range(max(entries)+1):
                    if t in entries:
                        s,usual = states[t],rows[t]["reply"]
                        check(state(raw,game["view"],game["features"])==s,"Different starting GRF state")
                        snapshot = env.get_state()
                        tail = [ids[r["action"]] for r in rows[t+1:t+WINDOW]]
                        arms = {}
                        for key in buttons(s,usual):
                            traces = []
                            for _ in range(1 if key==usual else 2):
                                env.set_state(snapshot)
                                traces.append([state(env.step(button)[0][0],game["view"],game["features"])
                                               for button in [ids[keys[key]],*tail]])
                            check(traces[-1]==(states[t+1:t+WINDOW+1] if key==usual else traces[0]),
                                  "Defensive footwork failed exact replay")
                            arms[key] = outcome(s,traces[-1])
                        expected = entries[t]["arms"]["usual"]
                        check(all(arms[usual][k]==v for k,v in expected.items()),"Different incumbent result")
                        events.append(dict(tick=t,usual=usual,arms=arms))
                        env.set_state(snapshot)
                    raw = env.step(ids[rows[t]["action"]])[0][0]
            finally:
                env.close()
    save(dest,dict(source=game_hash,seed=game["seed"],events=events))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),pairs=signature(PAIRS/"design.json"),
        method="Replay each legal standard defensive first input in every detected box entry with five seconds of "
        "unchanged follow-up controls. Preserve the incumbent button including extended actions. Verify the usual "
        "trajectory against the saved match and each alternative twice. Count goals, three-tick regains, box time "
        "and whether an opposing penalty was awarded. Use 80 training and 20 tuning matches; grade decisions on "
        "40 public and 60 separate Hard fixtures. Future observations are available only for grading."))
    with ProcessPoolExecutor(2) as pool:
        for group,paths in fixtures().items():
            (OUT/group).mkdir(exist_ok=True)
            list(pool.map(replay,[(group,p) for p in paths]))
            print(group,len(paths),"matches replayed",flush=True)


if __name__=="__main__":
    main()
