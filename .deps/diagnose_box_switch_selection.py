"""Check the native shirt on a diagnostic switch from each sampled reception."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

from box_receiver_handoff import opportunity
from compare_box_receiver_handoffs import OUT, opening, player, source_paths
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from opponent_receiver import probabilities, weights
from short_pass_projection import projected
from switch_forecast import encode


def check(path):
    from football_loop import state
    game=load_match(path)
    j=opening(game)
    if j is None:
        return
    rows=game["decisions"]
    s=rows[j]["state"]
    cfg=game["features"]["reachable_handoff"]
    odds=probabilities(*encode(s,rows[max(0,j-12):j]),weights(cfg["path"],cfg["sha256"]))
    guess=int(odds.argmax())
    side,helper,mine,gap=opportunity(rows,j)
    policy=json.loads((player("pressure")/"features.json").read_text())
    with simulator_slot():
        env,_,ids=setup(dict(game,features=policy),path)
        try:
            raw=env.reset()[0]
            for r in rows[:j]:
                raw=env.step(ids[r["action"]])[0][0]
            assert state(raw,12,policy)==s
            before=env.get_state()
            target=state(env.step(ids["switch"])[0][0],12,policy)
            after=state(env.step(ids["pressure"])[0][0],12,policy)
            env.set_state(before)
            standard=state(env.step(ids[rows[j]["action"]])[0][0],12,policy)
        finally:
            env.close()
    return dict(seed=game["seed"],frame=j,active=s["active"],kept=standard["active"],
                next=target["active"],predicted=guess,confidence=round(float(odds[guess]),3),helper=helper,
                pressed="pressure" in after["sticky"],same_carrier=target["possession"]==s["possession"],
                current_m=round(mine,1),helper_m=round(gap,1),carrier=side,
                actual_gap=round(dist(projected(target,"ours",target["active"],0),projected(target,"theirs",side,0)),1))


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for r in pool.map(check,source_paths()) if r]
    save(OUT/"native-switch-diagnostic.json",rows)
    print("mechanical diagnostic",len(rows),sum(r["active"]!=r["next"] for r in rows),sum(r["helper"]==r["next"] for r in rows),
          sum(r["next"]==r["predicted"] for r in rows),sum(r["pressed"] for r in rows))
