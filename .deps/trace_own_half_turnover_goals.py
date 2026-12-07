"""Follow the final home possession before each own-half turnover that led to a goal."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist
from statistics import median

from audit_medium_turnover_contacts import extract
from match_store import load_match,save
from shot_preparation import metres
from test_cover_behind_keeper import OUT,archives


def inspect(path):
    folder=OUT/"native-contacts"
    events=extract(path,folder)
    if not events:
        return []
    touches=json.loads((folder/path.name).read_text())["touches"]
    g=load_match(path)
    rows=g["decisions"]
    for e in events:
        end=e["last_own_possession"]
        n=e["last_owner"]
        own_start=end
        while own_start and rows[own_start-1]["state"]["possession"]==[0,n]:
            own_start-=1
        s=rows[own_start]["state"]
        previous=next((i for i in range(own_start-1,max(-1,own_start-90),-1)
                       if rows[i]["state"]["possession"]!=[-1,-1] or rows[i]["state"]["mode"]!="normal"),None)
        entry="unknown"
        if previous is not None:
            prior=rows[previous]["state"]
            side,shirt=prior["possession"]
            if prior["mode"]!="normal" or any(r["state"]["mode"]!="normal" for r in rows[previous:own_start+1]):
                entry="restart"
            elif side==1:
                entry="opponent"
            elif side==0 and shirt==n:
                entry="same player recovered"
            elif side==0:
                delivered=any(max(0,previous-2)<=a["tick"]<own_start and a["team"]==0 and a["shirt"]==shirt
                              and a["type"]=="kicked" and a["action"] in ("short pass","long pass","high pass")
                              for a in touches)
                entry="teammate pass" if delivered else "teammate other"
        positions=[metres(r["state"]["ours"][n]) for r in rows[own_start:end+1]]
        e.update(entry=entry,continuous_ticks=end-own_start+1,controlled_at_entry=s["active"]==n,
            opening_buttons="".join(r["reply"] for r in rows[own_start:min(end+1,own_start+8)]),
            travel_metres=round(sum(dist(p,q) for p,q in zip(positions,positions[1:])),2))
    return events


def main():
    coverage=json.loads((OUT/"concession-coverage.json").read_text())
    affected={g["seed"] for g in coverage["goals"] if g["origin"]=="own_half_turnover"}
    paths=[p for p in archives() if int(p.stem[6:]) in affected]
    (OUT/"native-contacts").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        records=[r for group in pool.map(inspect,paths) for r in group]
    assert len(records)==coverage["counts"]["own_half_turnover"]
    summary=dict(turnovers=len(records),native_last_contact=Counter(r["outcome"] for r in records),
                 possession_source=Counter(r["entry"] for r in records),
                 possession_median_seconds=median(r["continuous_ticks"] for r in records)/10,
                 regained_and_lost_within_half_second=sum(r["entry"]=="opponent" and r["continuous_ticks"]<=5 for r in records))
    save(OUT/"turnover-contacts.json",dict(summary=summary,cases=records))
    print(summary,flush=True)


if __name__=="__main__":
    main()
