"""Check the visible receiver forecast against the engine pass target on independent matches."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

from attribute_native_offside_touches import replay_touches
from match_store import load_match, save
from restart_mark_runner import intended
from restart_switch_choice import release
from test_hosted_restart_switch import BASE, OUT as PARENT

OUT = PARENT / "mark-the-receiver"


def one(job):
    group,path=job
    dest=OUT/group/path.name
    if dest.exists():
        return json.loads(dest.read_text())
    game=load_match(path)
    rows=game["decisions"]
    flight=json.loads((PARENT/"flight-model.json").read_text())
    starts=[i for i in range(1,len(rows)) if release(rows,i)]
    if group=="original-targets":
        saved=json.loads((PARENT/"native-targets"/path.name).read_text())
        kicks={k["release"]+1:k["targets"]["released"] for k in saved if k["targets"]}
    else:
        native=replay_touches(path,game,set(starts),True)
        targets={}
        touches=[]
        for line in native:
            tag,*fields=line.split()
            if tag not in {"P","T"}:
                continue
            tick,ms,side,n,act=map(int,fields[:5])
            if side!=1 or act!=6:
                continue
            if tag=="P":
                targets[ms,n]=int(fields[7])
            elif fields[5]=="0":
                touches.append((tick,ms,n))
        kicks={}
        for i in starts:
            nearest=min(touches,key=lambda a:abs(a[0]-(i-1)),default=None)
            if nearest and abs(nearest[0]-(i-1))<=2:
                kicks[i]=targets.get((nearest[1],nearest[2]))
    events=[]
    for i in starts:
        if rows[i]["state"]["ball_direction"][2]<=.4:
            continue
        n=intended(rows,i,flight)
        events.append(dict(seed=game["seed"],tick=i,predicted=n,actual=kicks.get(i)))
    save(dest,events)
    return events


if __name__=="__main__":
    groups={"original-targets":[p for stage in ("development","confirmation")
                                for p in (BASE/stage/"danger_read").glob("match-*.json")],
            "independent-targets":list((PARENT/"development/usual").glob("match-*.json"))}
    assert not {p.name for p in groups["original-targets"]} & {p.name for p in groups["independent-targets"]}
    report={}
    for name,paths in groups.items():
        (OUT/name).mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            events=[e for rs in pool.map(one,[(name,p) for p in paths]) for e in rs]
        report[name]=dict(games=len(paths),kicks=len(events),matched=sum(e["actual"] is not None for e in events),
                          correct=sum(e["actual"] is not None and e["actual"]==e["predicted"] for e in events),
                          targets=Counter(str(e["actual"]) for e in events))
        print(name,report[name],flush=True)
    save(OUT/"targets.json",report)
