"""Identify which team took each free kick, the native whistle, and the goals following it."""
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

from attribute_native_offside_touches import FUNCTION,TOUCH,replay_touches
from fit_counterattack_actions import OUT
from match_store import load_match,save
from review_loft_concessions import origin
from test_cover_behind_keeper import archives

DEST=OUT/"free-kick-audit"


def one(job):
    group,path=job;cache=DEST/group/path.name
    if cache.is_file():
        return json.loads(cache.read_text())
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    spans=[];first=None;goals={}
    for i,r in enumerate(rows):
        s=r["state"]
        if i and s["score"][1]>rows[i-1]["state"]["score"][1]:
            o=origin(rows,i)
            if o["kind"]=="free_kick":
                goals[o["tick"]]=i
        if s["mode"]=="free_kick":
            if first is None:
                first=i
        elif first is not None:
            spans.append((first,i-1));first=None
    result=[]
    if spans:
        lines=replay_touches(path,g,{j for span in spans for j in span},True)
        events={tag:[] for tag in ("T","W")}
        for line in lines:
            token,*fields=line.split()
            if token in events:
                events[token].append(tuple(map(int,fields)))
        assert all(a[0]<=b[0] for a,b in zip(events["T"],events["T"][1:]))
        ticks=[e[0] for e in events["T"]]
        for begin,end in spans:
            pos=bisect_left(ticks,end-2)
            candidates=[v for v in events["T"][pos:pos+10] if end-2<=v[0]<=end+2 and v[5]==0]
            candidates.sort(key=lambda v:(abs(v[0]-end),v[1]))
            kick=candidates[0] if candidates else None
            whistle=next((v for v in reversed(events["W"]) if begin-3<=v[0]<=begin),None)
            if kick and whistle:
                assert kick[2]!=whistle[2]
            first_owner=None
            for row in rows[end+1:end+41]:
                after=row["state"]
                if after["mode"]!="normal" or after["score"]!=rows[end]["state"]["score"]:
                    break
                if after["possession"][0]>=0:
                    first_owner=after["possession"]
                    break
            result.append(dict(seed=g["seed"],start=begin,kick=end,team=kick[2] if kick else None,
                shirt=kick[3] if kick else None,action=FUNCTION[kick[4]] if kick else None,
                offside_by=whistle[2] if whistle else None,first_owner=first_owner,
                x=round(54.4*rows[end]["state"]["ball"][0],1),conceded_at=goals.get(end)))
    assert set(goals)<=set(r["kick"] for r in result),path
    save(cache,result);return result


if __name__=="__main__":
    dests={"archive":list(archives())}
    name,stage=(sys.argv[1:] or ("danger_read","development"))
    for mode in ("usual",name):
        paths=sorted((OUT/name/stage/mode).glob("match-*.json"));assert len(paths)==20
        dests[f"{name}-{stage}-{mode}"]=paths
    for group,paths in dests.items():
        (DEST/group).mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            data=[r for rs in pool.map(one,[(group,p) for p in paths]) for r in rs]
        goals=[r for r in data if r["conceded_at"]]
        def tally(rs):
            return Counter(("ours" if r["team"]==0 else "theirs" if r["team"]==1 else "unresolved")+" "+
                (r["action"] or "unknown")+(" after offside" if r["offside_by"] is not None else "") for r in rs)
        report=dict(matches=len(paths),free_kicks=len(data),conceded=len(goals),kicks=tally(data),goals=tally(goals),events=goals)
        save(DEST/(group+".json"),report)
        print(group,report["free_kicks"],report["conceded"],report["goals"],flush=True)
