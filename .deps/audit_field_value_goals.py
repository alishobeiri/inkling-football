"""Cover each score increment, including goals without a recorded opposing carrier."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import orjson
from test_field_value_defense import OUT, ROOT, SOURCE, config
from field_value_defense import approach
from match_store import save


def archive():
    source = SOURCE/"features.json"
    signature = sha256(source.read_bytes()).digest()
    by_seed = {}
    for candidate in (ROOT/"runs").rglob("features.json"):
        if OUT in candidate.parents or candidate.stat().st_size!=source.stat().st_size:
            continue
        if sha256(candidate.read_bytes()).digest()!=signature:
            continue
        for f in candidate.parent.glob("match-*.json"):
            if f.stem[6:].isdigit():
                by_seed.setdefault(int(f.stem[6:]), f)
    return sorted(by_seed.values())


def trace(path, grid):
    g=orjson.loads(path.read_bytes())
    rows=g["decisions"]+[{"state":g["final_state"]}]
    records=[]
    assert g["finished"] and g["frames"]==len(rows)-1==3001
    for i in range(1,len(rows)):
        now=rows[i]["state"]
        if now["score"][1]==rows[i-1]["state"]["score"][1]:
            continue
        start=max(0,i-100)
        history=rows[start:i]
        last_ours=max((j for j,r in enumerate(history,start) if r["state"]["possession"][0]==0
                       and not (r["state"]["possession"][1]==0 and r["state"]["ball"][0]<-1)),default=None)
        restart=max((j for j,r in enumerate(history,start) if r["state"]["mode"]!="normal"),default=None)
        boundary=max(x for x in [start,last_ours,restart] if x is not None)
        carriers=[(j,r["state"]["possession"][1]) for j,r in enumerate(rows[boundary:i],boundary)
                  if r["state"]["possession"][0]==1 and r["state"]["mode"]=="normal"]
        first=carriers[0][1] if carriers else None
        final=carriers[-1][1] if carriers else None
        cues=[j for j in range(start,i) if approach(rows[j]["state"],grid)]
        if restart is not None and (last_ours is None or restart>=last_ours):
            origin=rows[restart]["state"]["mode"]
        elif last_ours is not None:
            origin="our possession"
        else:
            origin="open play already in progress"
        records.append(dict(seed=g["seed"],tick=i,origin=origin,first_carrier=first,last_carrier=final,
            has_our_half_loss=origin=="our possession" and rows[last_ours]["state"]["ball"][0]<0,
            had_cue=bool(cues),had_cue_in_final_attack=any(j>=boundary for j in cues),
            sight_of_carrier_ticks=len(carriers),last_ours=last_ours,last_restart=restart,
            central_direct=bool(carriers) and first==final and all(c==first for _,c in carriers)
                      and abs(rows[carriers[0][0]]["state"]["ball"][1])*83.6<12))
    assert len(records)==g["score"][1]
    return records


if __name__=="__main__":
    files=archive()
    with ProcessPoolExecutor(max_workers=3) as pool:
        reports=list(pool.map(partial(trace,grid=config()["opponent_concede_pct"]),files))
    goals=[g for gs in reports for g in gs]
    summary=dict(matches=len(files),goals=len(goals),origins=Counter(g["origin"] for g in goals),
        immediately_after_own_half_loss=sum(g["has_our_half_loss"] for g in goals),
        own_half_loss_with_subsequent_opponent_control=sum(g["has_our_half_loss"] and g["last_carrier"] is not None for g in goals),
        no_final_attacking_touch=sum(g["last_carrier"] is None for g in goals),
        cue_in_10s=sum(g["had_cue"] for g in goals),cue_in_final_attack=sum(g["had_cue_in_final_attack"] for g in goals),
        central_direct=sum(g["central_direct"] for g in goals),
        final_carriers=Counter(str(g["last_carrier"]) for g in goals))
    save(OUT/"incumbent-concession-origins.json",dict(summary=summary,goals=goals))
    print(summary)
