"""Check what the old range and receiver labels described on truly completed lobs."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import dist
import json
from match_store import load_match,save
from measure_pass_retention import OUT,GROUPS
from pass_length import options
from pending_pass_description import pending
from player_context import messages_at
from shot_preparation import metres
from trace_native_concessions import source


def bucket(value):
    return sum(value>=cut for cut in (10,18,25))


def check(job):
    path,receipts=job;game=load_match(path);rs=game["decisions"];cases=[]
    for receipt in receipts:
        kick=receipt["kick"];shirt=rs[kick]["state"]["active"];z=rs[kick]["state"]
        for i in range(kick,max(-1,kick-16),-1):
            r=rs[i];s=r["state"]
            if s["score"]!=z["score"] or s["mode"]!="normal" or s["active"]!=shirt or s["possession"]!=[0,shirt]:break
            if r["reply"]!="h":continue
            system,view=messages_at(game,i)
            if system["content"]!=game["features"]["pass_length"]["system"]:continue
            f=options(rs,i,"h")
            if f is None or "h=lofted pass" not in view["content"]:continue
            forecast=f["h"];distance=dist(metres(z["ball"]),metres(rs[receipt["first"]]["state"]["ball"]))
            cases.append(dict(seed=game["seed"],card=i,kick=kick,received=receipt["first"],pending=pending(rs,i) is not None,
                    forecast_distance=forecast["distance"],actual_distance=round(distance,1),
                    same_band=bucket(forecast["distance"])==bucket(distance),
                    same_receiver=forecast["receiver"]==receipt["receiver"],reported_free=forecast["space"]>=4,
                    free_at_receipt=receipt["gap"]>=4))
            break
    return cases


def main():
    native=json.loads((OUT/"native-receipts.json").read_text())
    seeds=defaultdict(list)
    for r in native["receipts"]:
        if r["action"]=="high pass":seeds[r["seed"]].append(r)
    paths=[p for s in GROUPS for p in source(s).glob("match-*.json")]
    jobs=[(p,seeds[int(p.stem[6:])]) for p in paths if int(p.stem[6:]) in seeds]
    with ProcessPoolExecutor(max_workers=3) as pool:cases=[r for v in pool.map(check,jobs) for r in v]
    counts={}
    for name,rs in (("all",cases),("during_windup",[v for v in cases if v["pending"]])):
        c=Counter()
        for v in rs:c.update(cases=1,same_band=v["same_band"],same_receiver=v["same_receiver"],
                    claimed_free=v["reported_free"],marked_when_called_free=v["reported_free"] and not v["free_at_receipt"])
        counts[name]=c
    save(OUT/"verified-lob-previews.json",dict(counts=counts,cases=cases));print(counts,flush=True)


if __name__=="__main__":main()
