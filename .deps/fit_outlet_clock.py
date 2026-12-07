"""Calibrate how quickly a presser can turn toward the stopped carrier using separated match cohorts."""
from collections import Counter
import json

from match_store import load_match,save
from outlet_clock import chasing_ticks
from test_circulation import OUT


def evaluate(stage,records,choices):
    by_seed={}
    for r in records:
        by_seed.setdefault(r["seed"],[]).append(r)
    counts={p:Counter() for p in choices}
    for seed,rs in by_seed.items():
        game=load_match(OUT/stage/"draw"/f"match-{seed}.json")
        for r in rs:
            s=game["decisions"][r["tick"]]["state"]
            for p,c in counts.items():
                warn=chasing_ticks(s,*p) is not None
                contact=r["actual"] is not None
                c.update(n=1,actual=contact,alert=warn,correct=warn and contact)
    return counts


if __name__=="__main__":
    root=OUT/"release-clock"
    data=json.loads((root/"calibration.json").read_text())
    choices=[(d,v) for d in (1,2,3) for v in (.45,.65,.85)]
    train=evaluate("development",data["development"]["cases"],choices)
    def f1(c):
        return 2*c["correct"]/max(1,c["actual"]+c["alert"])
    selected=max(choices,key=lambda p:(f1(train[p]),-train[p]["alert"]))
    check=evaluate("confirmation",data["confirmation"]["cases"],[selected])[selected]
    # Present a caution only if on held-out decisions it beats the overall event rate
    # by at least a factor of two and catches a third of the observed contacts.
    passed=(check["alert"]>0 and check["correct"]/check["alert"]>=2*check["actual"]/check["n"]
            and check["correct"]*3>=check["actual"])
    save(root/"model.json",dict(delay=selected[0],pace=selected[1],development=train[selected],confirmation=check,passed=passed))
    print(selected,train[selected],check,passed,flush=True)
