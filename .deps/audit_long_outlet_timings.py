"""Match long-pass button sequences in our half to actual contact, recovery and first concessions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist

from match_store import load_match, save
from shot_preparation import metres
from test_receipt_outlet_matches import STUDY
from trace_native_concessions import scan


OUT = STUDY / "long-release"


def audit(path):
    game = load_match(path)
    rows = game["decisions"] + [dict(state=game["final_state"])]
    native = scan((path, OUT / "native"))
    starts, seen = [], set()
    for i, row in enumerate(rows[:-1]):
        s = row["state"]
        if s["score"][1]:
            break
        side, n = s["possession"]
        if row["action"] not in ("high_pass", "long_pass") or side != 0 or n == 0 or s["active"] != n:
            continue
        if s["ball"][0] >= 0 or s["mode"] != "normal":
            continue
        if (i, n) in seen:
            continue
        downstream = rows[i+1:min(i+101, len(rows))]
        end = next((i+j for j,r in enumerate(downstream,1) if
                    r["state"]["possession"][0] == 1 or
                    (r["state"]["possession"][0] == 0 and r["state"]["possession"][1] != n) or
                    r["state"]["mode"] != "normal" or r["state"]["score"] != s["score"]), i+len(downstream))
        seen.update((j,n) for j in range(i,end+1))
        contacts = [e for e in native["touches"] if i <= e["tick"] < end and e["shirt"] == n and
                    e["team"] == 0 and e["type"] == "kicked" and "targets" in e]
        kick = contacts[0] if contacts else None
        z = rows[end]["state"]
        next_owner = z["possession"] if z["score"] == s["score"] and z["mode"] == "normal" else [-1,-1]
        goal = False
        if next_owner[0] == 1:
            for r in rows[end+1:min(end+101,len(rows))]:
                state = r["state"]
                if state["score"] != s["score"]:
                    goal = state["score"][1] > s["score"][1]
                    break
                if state["possession"][0] == 0 or state["mode"] != "normal":
                    break
        gap = min(dist(metres(s["ball"]),metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        starts.append(dict(seed=game["seed"],tick=i,first_button=row["action"],shirt=n,gap_m=round(gap,2),
                           receiver=kick["targets"][-1] if kick else None,release=kick["action"] if kick else None,
                           time_to_kick_ticks=kick["tick"]-i if kick else None,
                           possession_changed_at=end,next_owner=next_owner,conceded=goal))
    return starts


if __name__ == "__main__":
    (OUT / "native").mkdir(parents=True, exist_ok=True)
    paths=[p for group in ("development","confirmation") for p in sorted((STUDY/group/"learned").glob("match-*.json"))]
    assert len(paths)==40
    with ProcessPoolExecutor(max_workers=2) as pool:
        cases=[r for rs in pool.map(audit, paths) for r in rs]
    groups=defaultdict(Counter)
    for r in cases:
        labels=("all","within_2m" if r["gap_m"]<=2 else "over_2m")
        for k in labels:
            groups[k].update(attempts=1,actual_kick=r["release"] is not None,
                             same_kick=r["release"]==r["first_button"].replace("_"," "),
                             opponent_first=r["next_owner"][0]==1,
                             conceded=r["conceded"],conceded_without_kick=r["conceded"] and r["release"] is None)
    save(OUT/"result.json",dict(matches=len(paths),stats=groups,cases=cases))
    print(groups,flush=True)
