"""Summarize visibly different kinds of pass in the held-out match archive."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from fit_pass_counter_risk import OUT,consequence,fixtures
from match_store import load_match,save
from pass_counter_risk import POWER,pass_facts,ready


def measure(path):
    g=load_match(path)
    rows=g["decisions"]+[dict(state=g["final_state"])]
    c=defaultdict(Counter)
    for i,row in enumerate(rows[:-140]):
        k=row["reply"]
        if k not in POWER or not ready(rows,i):
            continue
        x,f=pass_facts(rows,i,k)
        lost,danger,attack,ga,gf,completed=consequence(rows,i)
        own=x[3]<0
        key=("own half" if own else "their half", "blocked" if f["lane"]<2.5 else "open",
             "marked" if f["room"]<3.5 else "free")
        groups=[" / ".join(key)," / ".join(key[:2])]
        if own and f["progress"]<=3 and f["lane"]<2.5:
            groups.append("square or backwards in own half, blocked lane")
        if own and f["progress"]>3 and f["lane"]>=2.5 and f["room"]>=3.5:
            groups.append("forward from own half, open lane and free receiver")
        if x[3]>27 and x[4]>15 and abs(f["end"][1])*54.4<16 and f["end"][0]*54.4>=32:
            groups.append("from high and wide into the middle")
        for group in groups:
            c[group].update(n=1,lost=lost,dangerous=danger,attack=attack,completed=completed,gf=gf,ga=ga)
    return c


if __name__=="__main__":
    totals=defaultdict(Counter)
    paths=fixtures()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for part in pool.map(measure,paths):
            for k,v in part.items():
                totals[k].update(v)
    save(OUT/"visible-pass-types.json",dict(matches=len(paths),categories=totals))
    for k,v in totals.items():
        print(k,v,flush=True)
