"""Recover the actual native receiver and the sequence of requested inputs on our goalward passes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from attribute_native_offside_touches import FUNCTION, replay_touches
from hard_evals import check, read, signature, verified_game
from match_store import save
from passing_targets import held_key
from shot_preparation import metres
from trace_first_control_in_our_box import FIXTURES, OUT as PARENT


OUT = PARENT/"no-entry-kicks/our-last-passes"
BUTTON = {"short pass":"p", "long pass":"l", "high pass":"h"}


def inspect(job):
    path, result = job
    seed=result["seed"]
    k=result["last_deliberate_kick"]
    g=verified_game(path.parent,seed)
    rows=g["decisions"]
    tick=k["tick"]
    end=tick+1
    final=rows[end]["state"] if end<len(rows) else g["final_state"]
    check(signature(path)==result["source"],"Different goalward pass trace")
    trace=replay_touches(path,dict(g,decisions=rows[:end],final_state=final),set(range(end)),True)
    candidates=[]
    for line in trace:
        parts=line.split()
        if parts[0]!="P":
            continue
        step,ms,team,shirt,fn,initial,refined,selected=map(int,parts[1:9])
        if (step,ms,team,shirt)==(tick,k["ms"],0,k["shirt"]) and FUNCTION[fn]==k["action"]:
            candidates.append(dict(initial=initial,refined=refined,release=selected,turn_angle=float(parts[9]),
                                   animation_frame=int(parts[10])))
    check(len(candidates)<=1,"Multiple conflicting target records")
    prior=max((c["tick"] for c in result["contacts"] if c["ms"]<k["ms"] and c["kind"]=="kicked"
               and c["action"] in set(BUTTON)|{"shot","header"}),default=-1)
    recent=[]
    for t in range(max(0,tick-20,prior+1),tick+1):
        row=rows[t]
        if row["state"]["active"]!=k["shirt"]:
            continue
        s=row["state"]
        recent.append(dict(tick=t,button=row["reply"],owner=s["possession"],held=held_key(s),
                           ball=metres(s["ball"]),movement=metres(s["ours_direction"][k["shirt"]]),
                           keeper=metres(s["ours"][0])))
    requests=[r["tick"] for r in recent if r["button"]==BUTTON[k["action"]]]
    return dict(seed=seed,trace=signature(path),goal=result["goal"],physical_kick=k,
                target=candidates[0] if candidates else None, matching_requests=requests, recent_inputs=recent)


def main():
    source=PARENT/"no-entry-kicks/results.json"
    paths={int(Path(v).stem[6:]):Path(v) for v in read(FIXTURES)["fixtures"]}
    cases=[r for r in read(source)["records"] if (k:=r["last_deliberate_kick"]) and k["team"]==0 and k["action"] in BUTTON]
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(inspect,[(paths[r["seed"]],r) for r in cases]))
    save(OUT/"results.json",dict(source=signature(source),cases=results))
    print([(r["seed"],r["physical_kick"]["action"],r["target"],r["matching_requests"]) for r in results],flush=True)


if __name__=="__main__":
    main()
