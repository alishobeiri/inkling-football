"""Separate a useful handover from simply spending one tick without steering or pressing."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_danger_receipt_evals import WINDOW,metrics
from hard_evals import check,read,signature,verified_game
from hard_receiver_defense_evals import marking
from match_store import save
from replay_box_entry_choices import OUT as NATIVE,fixtures


OUT = NATIVE/"press-or-switch"/"switch-versus-idle"


def inspect(job):
    from football_loop import state
    path, event = job
    g = verified_game(path.parent,int(path.stem[6:]))
    tick,carrier = event["tick"],event["carrier"]
    rows = g["decisions"]
    fs = dict(g["features"],pressure=True)
    with simulator_slot():
        env,keys,ids = setup(dict(g,features=fs),path)
        try:
            raw = env.reset()[0]
            for row in rows[:tick]:
                raw = env.step(ids[row["action"]])[0][0]
            before = state(raw,g["view"],fs)
            check(before==rows[tick]["state"],"Different initial defender")
            snap = env.get_state()
            branches = {}
            for b in ("w","5"):
                controls = [b,*[r["reply"] for r in rows[tick+1:tick+WINDOW]]]
                first = None
                for _ in range(2):
                    env.set_state(snap)
                    future = [state(env.step(ids[keys[k]])[0][0],g["view"],fs) for k in controls]
                    if first is not None:
                        check(first==future,"Native controls did not repeat")
                    first = future
                branches[b] = first
        finally:
            env.close()
    result = {b:dict(**metrics(before,z),after=marking(z[0],carrier)) for b,z in branches.items()}
    check(result["w"]["conceded"]==event["arms"]["switch"]["conceded"],"Switch did not repeat the original outcome")
    difference = next((j for j,(a,b) in enumerate(zip(branches["w"],branches["5"],strict=True),1) if a!=b),None)
    return dict(seed=g["seed"],tick=tick,before=marking(before,carrier),first_different_observation=difference,
                switch=result["w"],idle=result["5"])


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),native=signature(NATIVE/"design.json"),
        method="On every public warning where switching protected a clean sheet and pressing conceded, "
               "compare a native switch to one idle input. All 49 later controls stay identical. Verify both "
               "continuations twice, the assigned shirt on the next tick and the first divergent observation."))
    tasks = [(p,e) for p in fixtures()["public"] for e in read(NATIVE/"public"/p.name)["events"]
             if not e["arms"]["switch"]["conceded"] and e["arms"]["controlled_press"]["conceded"]]
    with ProcessPoolExecutor(1) as pool:
        rows = list(pool.map(inspect,tasks))
    result = dict(cases=len(rows),same_tape_outcome=sum(r["first_different_observation"] is None for r in rows),
                  idle_also_safe=sum(not r["idle"]["conceded"] for r in rows),rows=rows)
    save(OUT/"results.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
