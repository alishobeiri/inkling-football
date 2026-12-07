"""Measure whether a single available button could still change the recorded failed regain."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from action_availability import inactive_buttons, distant_touch
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from play_first_touch_context import OUT as PRIOR
from short_pass_projection import UNIT
from test_contact_refresh import OUT as MAIN

OUT=MAIN/"own-half-contact-review/timing"


def options(row,keys):
    s=row["state"]
    buttons=list(UNIT)+["5","x","R" if "sprint" in s["sticky"] else "r"]
    if s["possession"]==[0,s["active"]]:
        buttons.extend(("p","l","h","s"))
    elif s["active"] and s["mode"]=="normal":
        if not distant_touch(s,5):buttons.extend(("t","c"))
        buttons.append("w")
    available=keys.keys()-inactive_buttons(s)
    return list(dict.fromkeys([row["reply"],*(k for k in buttons if k in available)]))


def one(job):
    from football_loop import state
    path,entries=job;g=load_match(path);rows=g["decisions"];records=[]
    anchors={}
    for e in entries:
        last=e["origin_tick"];first=last-e["touch_ticks"]+1
        for label,tick in (("before",first-3),("first_touch",first),("after",last+1)):
            anchors.setdefault(tick,[]).append((e,label))
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0]
            for i,row in enumerate(rows[:max(anchors)+1]):
                if i in anchors:
                    assert state(raw,g["view"],g["features"])==row["state"]
                    snap=env.get_state()
                    for e,label in anchors[i]:
                        end=min(len(rows),e["goal"]+50)
                        outcomes={}
                        for key in options(row,keys):
                            env.set_state(snap);first_conceded=None;regain=0;held=False;live=True
                            for t in range(i,end):
                                button=key if t==i else rows[t]["reply"]
                                obs=env.step(ids[keys[button]])[0][0]
                                if first_conceded is None and int(obs["score"][1])>e["before"][1]:first_conceded=t+1
                                live=live and int(obs["game_mode"])==0 and list(obs["score"])==e["before"]
                                if live and t<i+40:
                                    regain=regain+1 if int(obs["ball_owned_team"])==0 else 0
                                    held|=regain>=5
                            if key==row["reply"]:
                                expected=rows[end]["state"] if end<len(rows) else g["final_state"]
                                assert first_conceded==e["goal"] and state(obs,g["view"],g["features"])==expected
                            outcomes[key]=dict(conceded=first_conceded,secured=bool(held))
                        records.append(dict(seed=g["seed"],goal=e["goal"],tick=i,phase=label,usual=row["reply"],
                                            current_player=row["state"]["active"],original_owner=e["shirt"],actions=outcomes))
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
        finally:env.close()
    save(OUT/path.name,dict(records=records))
    return records


def main():
    OUT.mkdir(exist_ok=True)
    entries=json.loads((OUT.parent/"report.json").read_text())["records"]
    cases=[e for e in entries if e["kind"]=="brief_regain_without_kick"]
    frozen_json(OUT/"design.json",dict(events=[[e["seed"],e["goal"]] for e in cases],
        method="Mechanics diagnostic on all 22 known failed regains. Restore the match three ticks before first possession, on its first tick, and one tick after losing it. Change exactly one native button, keep the rest of the saved inputs fixed and run to five seconds beyond the original goal (or full time). Check the original button recreates the full archived state at that horizon. Counts of avertable goals are hindsight upper bounds from selected failures, not policy results."))
    paths={}
    for e in cases:
        seed=e["seed"]
        path=next(PRIOR.glob(f"*/coached/match-{seed}.json")) if seed<19225 else next(MAIN.glob(f"*/current/match-{seed}.json"))
        paths.setdefault(path,[]).append(e)
    with ProcessPoolExecutor(2) as pool:rows=[r for batch in pool.map(one,paths.items()) for r in batch]
    totals={}
    for phase in ("before","first_touch","after"):
        rs=[r for r in rows if r["phase"]==phase];assert len(rs)==len(cases)
        counts=Counter()
        for r in rs:
            saved=[k for k,v in r["actions"].items() if v["conceded"] is None]
            counts.update(cases=1,trials=len(r["actions"]),at_least_one_avoids=bool(saved),
                          movement_avoids=any(k in UNIT for k in saved),kick_avoids=any(k in "plhs" for k in saved),
                          secure_and_avoid=any(r["actions"][k]["secured"] for k in saved))
        totals[phase]=counts
    save(OUT/"report.json",dict(totals=totals,examples={r["phase"]:r for r in rows if r["seed"]==19298}))
    print(json.dumps(totals),flush=True)


if __name__=="__main__":main()
