"""Count which first pass requests after a regain become physical kicks before a rival touches."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json

from compare_space_before_pass import OUT as STUDY
from match_store import load_match,save
from shot_preparation import metres
from trace_native_concessions import scan


OUT = STUDY/"receiver-place"
KICKS = {"p":"short pass","l":"long pass","h":"high pass"}


def audit(path):
    contact_folder = OUT/"native-turnover-causes"
    touches = scan((path,contact_folder))["touches"]
    g = load_match(path)
    rows = g["decisions"]
    records = []
    last_team = regain = None
    for t,row in enumerate(rows[:-20]):
        s = row["state"]
        if s["mode"] != "normal" or (t and s["score"]!=rows[t-1]["state"]["score"]):
            last_team = regain = None
            continue
        team,n = s["possession"]
        if team < 0:
            continue
        if team == 0 and last_team == 1:
            regain = (t,n)
        last_team = team
        if (team != 0 or not regain or t-regain[0]>2 or n!=regain[1] or n==0 or n!=s["active"]
                or s["ball"][0]>=0 or row["reply"] not in KICKS):
            continue
        regain = None
        here = metres(s["ours"][n])
        gap = min(dist(here,metres(pos)) for on,pos in zip(s["theirs_active"],s["theirs"]) if on)
        result = "unresolved"
        for e in touches:
            if e["tick"] < t:
                continue
            if e["tick"]>=t+20 or rows[e["tick"]]["state"]["mode"]!="normal" or rows[e["tick"]]["state"]["score"]!=s["score"]:
                break
            if e["team"]==1:
                result = "opponent touched first"
                break
            if e["shirt"]!=n:
                result = "other teammate first"
                break
            if e["action"] in (*KICKS.values(),"shot") and e["type"]=="kicked":
                result = "requested kick" if e["action"]==KICKS[row["reply"]] else "different kick"
                break
        records.append(dict(seed=g["seed"],tick=t,shirt=n,gap=gap,requested=KICKS[row["reply"]],result=result))
    return records


def main():
    (OUT/"native-turnover-causes").mkdir(exist_ok=True)
    paths=[p for d in (STUDY,OUT) for p in sorted((d/"development/usual").glob("match-*.json"))]
    assert len({p.name for p in paths}) == len(paths) == 40
    with ProcessPoolExecutor(max_workers=3) as pool:
        events=[ev for row in pool.map(audit,paths) for ev in row]
    by_gap=defaultdict(Counter)
    for e in events:
        by_gap["inside_1.5m" if e["gap"] < 1.5 else "at_least_1.5m"][e["result"]] += 1
    save(OUT/"first-pass-release.json",dict(games=len(paths),by_gap=by_gap,events=events,method=
        "First open-play pass request by a controlled outfielder in our own half within two ticks of taking "
        "possession from the opponent. Look ahead up to two seconds for the requested native kick or the first "
        "different player to touch the ball. Count at most one request per regain. An earlier queued action can "
        "also produce a matching kick. These figures describe observed events, not the effect of changing the button."))
    print(dict(by_gap),flush=True)


if __name__ == "__main__":
    main()
