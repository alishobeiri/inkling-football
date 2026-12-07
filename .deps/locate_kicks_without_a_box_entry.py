"""Identify the physical kick before each first concession with no controlled opposition entry."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from attribute_native_offside_touches import FUNCTION, TOUCH, replay_touches
from hard_evals import check, read, signature, verified_game
from match_store import save
from shot_preparation import M, metres
from trace_first_control_in_our_box import FIXTURES, OUT, in_box
from trace_the_kick_before_first_concessions import PASSES


DEST=OUT/"no-entry-kicks"


def locate(job):
    path,goal=job
    output=DEST/path.name
    source=signature(path)
    if output.exists():
        prior=read(output)
        check(prior["source"]==source and prior["goal"]==goal,"Different no-entry fixture")
        return prior
    game=verified_game(path.parent,int(path.stem[6:]))
    rows=game["decisions"]
    after=rows[goal]["state"] if goal<len(rows) else game["final_state"]
    check(rows[goal-1]["state"]["score"][1]==0 and after["score"][1]==1,"Different first goal")
    prefix=dict(game,decisions=rows[:goal],final_state=after)
    contacts=[]
    for line in replay_touches(path,prefix,set(range(goal)),True):
        tag,*rest=line.split()
        if tag!="T":
            continue
        tick,ms,team,shirt,fn,touch=map(int,rest)
        if max(0,goal-50)<=tick<goal:
            contacts.append(dict(tick=tick,ms=ms,team=team,shirt=shirt,action=FUNCTION[fn],kind=TOUCH[touch]))
    deliberate=[c for c in contacts if c["kind"]=="kicked" and c["action"] in PASSES|{"shot","header"}]
    last=deliberate[-1] if deliberate else None
    details=None
    if last:
        s=rows[last["tick"]]["state"]
        point=metres(s["ball"])
        details=dict(**last,inside=in_box(s),distance=round(dist(point,(-M,0)),2),owner=s["possession"],
                     active=s["active"],input_at_contact=rows[last["tick"]]["action"],
                     later_contacts=[c for c in contacts if c["ms"]>last["ms"]])
    record=dict(seed=game["seed"],source=source,goal=goal,last_deliberate_kick=details,contacts=contacts)
    save(output,record)
    return record


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    reference=read(OUT/"results.json")
    paths={int(Path(s).stem[6:]):Path(s) for s in read(FIXTURES)["fixtures"]}
    jobs=[(paths[g["seed"]],g["first_goal"]) for g in reference["games"] if g["first_goal"] is not None and not g["entry_before_goal"]]
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(locate,jobs))
    counts=Counter()
    for r in rows:
        shot=r["last_deliberate_kick"]
        name="no deliberate contact in five seconds"
        if shot:
            name=f'{"our" if shot["team"]==0 else "their"} {shot["action"]} {"inside" if shot["inside"] else "outside"}'
        counts[name]+=1
    save(DEST/"results.json",dict(matches=len(rows),counts=counts,records=rows))
    print(len(rows),counts,flush=True)


if __name__=="__main__":
    main()
