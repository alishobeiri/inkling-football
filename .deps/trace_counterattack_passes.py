"""Read the opponent's actual first pass on each known scoring counter."""
from concurrent.futures import ProcessPoolExecutor
import json
from tempfile import TemporaryDirectory
from pathlib import Path

from fit_counterattack_actions import OUT
from match_store import load_match, save
from test_cover_behind_keeper import archives
from test_first_time_regain_outlet import OUT as PRIOR
from trace_native_concessions import scan


def one(job):
    e,path=job
    # The native observer owns a process-global file handle. Each game needs its own process.
    with TemporaryDirectory() as tmp:
        data=scan((path,Path(tmp)))
    assert len(data["touches"])>100 and all(a["tick"]<=b["tick"] for a,b in zip(data["touches"],data["touches"][1:]))
    save(OUT/"native-known"/path.name,data)
    rs=load_match(path)["decisions"];start=e["start"];end=start+e["ticks"]
    contacts=[a for a in data["touches"] if start<=a["tick"]<end and a["team"]==1]
    passes=[a for a in contacts if a["type"]=="kicked" and a["action"] in ("short pass","long pass","high pass")]
    result=dict(seed=e["seed"],start=start,passes=len(passes))
    if passes:
        first=passes[0];t=first["tick"];n=first["shirt"]
        receiver=next((j for j in range(t+1,end) if rs[j]["state"]["possession"][0]>=0 and
                       rs[j]["state"]["possession"]!=[1,n]),None)
        result.update(type=first["action"],passer=n,first_kick=t,start_to_first_s=(t-start)/10,
            receiver=rs[receiver]["state"]["possession"] if receiver is not None else None,
            first_pass_advance_m=round(54.4*(rs[t]["state"]["ball"][0]-rs[receiver]["state"]["ball"][0]),1)
                if receiver is not None else None)
    return result


if __name__=="__main__":
    entries=json.loads((PRIOR/"attacking-turnover-counters.json").read_text())["goals"]
    paths={int(p.stem[6:]):p for p in archives()}
    (OUT/"native-known").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(one,[(e,paths[e["seed"]]) for e in entries]))
    save(OUT/"native-known.json",data)
    print([(r["seed"],r["passes"],r.get("start_to_first_s"),r.get("receiver")) for r in data])
