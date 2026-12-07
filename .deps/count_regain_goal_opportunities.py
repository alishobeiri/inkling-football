"""Count where the first-touch cue was available on the preceding own-half loss."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from compare_regain_first_headings import OUT
from compare_two_release_routes import PREVIOUS,OUT as ROUTES
from compare_pass_and_touch_together import OUT as BOTH
from match_store import load_match,save
from regain_first_heading import arriving,cue
from review_loft_concessions import origin

def inspect(path):
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    outcomes=[]
    for t in range(1,len(rows)):
        if rows[t]["state"]["score"][1]==rows[t-1]["state"]["score"][1]:continue
        o=origin(rows,t);opportunities=[]
        if o["kind"]=="own_half_turnover":
            j=o["tick"];n=o["shirt"]
            for i in range(max(0,j-19),j+1):
                r=rows[i];s=r["state"]
                if s["active"]!=n or s["score"]!=rows[j]["state"]["score"] or not arriving(rows,i):continue
                choices={m:v[1]["alternative"] for m in ("space","outlet") if (v:=cue(rows,i,r["reply"],m))}
                if choices:opportunities.append(dict(tick=i,choices=choices))
        outcomes.append(dict(seed=g["seed"],goal=t,origin=o["kind"],opportunities=opportunities))
    return outcomes

if __name__=="__main__":
    folders=[PREVIOUS/"development/usual",ROUTES/"confirmation/usual",BOTH/"development/usual",ROUTES/"official-reference"]
    paths=[p for f in folders for p in sorted(f.glob("match-*.json"))];assert len({p.stem for p in paths})==len(paths)==80
    with ProcessPoolExecutor(max_workers=2) as pool:records=[r for a in pool.map(inspect,paths) for r in a]
    counts=Counter(r["origin"] for r in records);eligible=sum(bool(r["opportunities"]) for r in records)
    save(OUT/"baseline-goal-coverage.json",dict(matches=80,conceded=len(records),origins=counts,eligible=eligible,goals=records))
    print(len(records),counts,eligible)
