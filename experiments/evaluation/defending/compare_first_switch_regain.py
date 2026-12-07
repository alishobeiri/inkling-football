"""Compare the first divergent action after a manual switch on identical live states."""
from pathlib import Path
import json
from statistics import median
from audit_clean_defenses import first_regain
from compare_clean_defenses import OUT,SEEDS
from match_store import load_match,save
from switch_followup import transferred

def run():
    root=OUT/"development"
    results=[]
    for seed in SEEDS["development"]:
        rows={m:load_match(root/"medium"/m/f"match-{seed}.json")["decisions"] for m in ("usual","combined")}
        a,b=rows.values()
        i=next((i for i,(x,y) in enumerate(zip(a,b)) if x["reply"]!=y["reply"]),None)
        if i is None:
            assert all(x["state"]==y["state"] for x,y in zip(a,b))
            continue
        assert a[i]["state"]==b[i]["state"] and all(transferred(r,i) for r in rows.values())
        assert b[i]["reply"]=="c"
        results.append(dict(seed=seed,tick=i,from_shirt=b[i-1]["state"]["active"],to_shirt=b[i]["state"]["active"],
                            previous=b[i-1]["reply"],usual=a[i]["reply"],first=b[i]["reply"],held="pressure" in b[i+1]["state"]["sticky"],
                            next_key=b[i+1]["reply"],regain_ticks={m:first_regain(r,i) for m,r in rows.items()}))
    comparison={}
    for m in ("usual","combined"):
        times=[r["regain_ticks"][m] for r in results if r["regain_ticks"][m] is not None]
        comparison[m]=dict(within_5s=len(times),compared=len(results),median_s_among_wins=median(times)/10 if times else None)
    save(root/"paired-first-manual-switch.json",dict(results=results,comparison=comparison))
    print(comparison,[(r["seed"],r["tick"],r["held"],r["next_key"]) for r in results])
if __name__=="__main__":run()
