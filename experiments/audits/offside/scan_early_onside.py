"""Find the first viable early ground pass of each attack on a reserved set of full games."""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from compare_dribble_pursuit import ROOT
from match_store import load_match,save
from early_onside import window,briefing

BASE=ROOT/"runs/hard-development"
OUT=BASE/"early-onside"
SOURCE=BASE/"restart-reception/likely-opponent/development"
def one(p):
    game=load_match(p);points=[]
    for i,r in enumerate(game["decisions"][:-100]):
        if points and i-points[-1]["i"]<100:continue
        hit=window(game,i)
        if hit and briefing(game,i):
            points.append(dict(i=i,runner=hit[0],now=round(hit[1],1),soon=round(hit[2],1),late=round(hit[3],1),original=r["reply"]))
    return dict(path=str(p),points=points)
if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    fixtures=[p for level in ("medium","hard") for p in sorted((SOURCE/level/"usual").glob("match-*.json"))]
    with ProcessPoolExecutor(max_workers=3) as pool:cases=list(pool.map(one,fixtures))
    save(OUT/"openings.json",cases)
    print(Counter(p["original"] for g in cases for p in g["points"]))
