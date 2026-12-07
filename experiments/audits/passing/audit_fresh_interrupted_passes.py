"""Check which interrupted-pass warnings on unseen seeds actually became native kicks."""
from pathlib import Path
import json
from compare_interrupted_clearance import OUT
from match_store import load_match,save
from trace_native_concessions import scan


def run():
    results=json.loads((OUT/"development.json").read_text())
    root=OUT/"development"
    report=[]
    for change in results["changes"]:
        seed,j=change["seed"],change["tick"];out={}
        for arm in ("usual","wide"):
            folder=root/"native"/arm;folder.mkdir(exist_ok=True,parents=True)
            p=root/"medium"/arm/f"match-{seed}.json";g=load_match(p);rows=g["decisions"]
            native=scan((p,folder))["touches"];n=rows[j]["state"]["active"]
            touches=[e for e in native if j<=e["tick"]<j+21]
            kick=next((t for t in touches if t["team"]==0 and t["shirt"]==n and t["action"] in ("short pass","long pass","high pass") and t["type"]=="kicked"),None)
            out[arm]=dict(controlled=n,pass_made=kick,first_touches=touches)
        report.append(dict(seed=seed,tick=j,arms=out))
    save(root/"changed-kicks.json",report)
    print([(r["seed"],[(k,d["pass_made"]) for k,d in r["arms"].items()]) for r in report],flush=True)


if __name__=="__main__":run()
