"""Verify marked first-touch branches and identify who physically reached the ball first."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from audit_short_pass_aim import observer
from compare_regain_first_headings import OUT,MODES
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from replay_outlet_afterstates import files
from short_pass_projection import projected
from shot_preparation import metres


def verify(path):
    cases=json.loads((OUT/"branches"/path.name.replace("match-","seed-")).read_text())["records"]
    if not cases:return
    [case]=cases
    api=observer()
    from football_loop import state
    g=load_match(path);fs=g["features"];i=case["tick"]
    with simulator_slot(), TemporaryDirectory() as tmp:
        env,keys,ids=setup(g,path);trace=Path(tmp)/"contacts"
        try:
            raw=env.reset()[0]
            for row in g["decisions"][:i]:raw=env.step(ids[row["action"]])[0][0]
            initial=state(raw,12,fs);assert initial==g["decisions"][i]["state"]
            snap=env.get_state();n=initial["active"];p=metres(initial["ball"]);v=metres(initial["ball_direction"])
            end=(p[0]+2*v[0],p[1]+2*v[1])
            our_gap=dist(end,projected(initial,"ours",n,2))
            rival_gap=min(dist(end,projected(initial,"theirs",j,2)) for j,on in enumerate(initial["theirs_active"]) if on)
            result=dict(seed=g["seed"],tick=i,our_gap=our_gap,rival_gap=rival_gap,initial_owner=initial["possession"][0],arms={})
            for mode,a in case["arms"].items():
                env.set_state(snap);assert api.football_audit_open(bytes(trace))==0
                for j,k in enumerate(a["buttons"]):
                    api.football_audit_step(j)
                    obs=env.step(ids[keys[k]])[0][0]
                    if str(j+1) in a["checks"]:
                        s=state(obs,12,fs);assert state_hash(s)==a["checks"][str(j+1)]
                    if j==19:api.football_audit_open(None)
                assert j==299 and [s["score"][k]-initial["score"][k] for k in (0,1)]==a["goals"]
                touches=[x.split() for x in trace.read_text().splitlines() if x.startswith("T ")]
                first=next((x for x in touches if x[6]=="0"),None)
                result["arms"][mode]=dict(first_touch=None if first is None else [int(first[k]) for k in (1,3,4,5)],goals=a["goals"],own_ticks=a["own_ticks_2s"])
        finally:api.football_audit_open(None);env.close()
    return result


if __name__=="__main__":
    paths=files("fresh");assert len(paths)==40
    with ProcessPoolExecutor(max_workers=3) as pool:cases=[r for r in pool.map(verify,paths) if r]
    groups={}
    for label,rows in (("all",cases),("ours closer in 0.2s",[r for r in cases if r["our_gap"]<r["rival_gap"]]),("opponent as close or closer",[r for r in cases if r["our_gap"]>=r["rival_gap"]])):
        groups[label]={}
        for mode in MODES:
            c=Counter(cases=len(rows))
            for r in rows:
                a=r["arms"][mode];v=a["first_touch"]
                c.update(our_first=bool(v and v[1]==0),opponent_first=bool(v and v[1]==1),scored=a["goals"][0],conceded=a["goals"][1],own_ticks=a["own_ticks"])
            groups[label][mode]=c
    save(OUT/"replayed-contacts.json",dict(cases=cases,groups=groups));print(groups)
