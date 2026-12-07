"""Find every observable goal-line chase on the lead-aware player's full medium games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from compare_leading_offsides import OUT as PARENT
from goal_line_clearance import briefing
from match_store import load_match,save
from probe_goal_line_chase import SCENARIO

OUT=PARENT/"goal-line-chase"
def one(p):
    g=load_match(p);rows=g["decisions"]+[dict(state=g["final_state"])]
    out=[]
    for i,r in enumerate(rows[:-1]):
        if not briefing(g,i):continue
        end=min(i+90,len(rows)-1)
        z=next((row["state"] for row in rows[i+1:end+1] if row["state"]["score"]!=r["state"]["score"]),rows[end]["state"])
        out.append(dict(seed=g["seed"],path=str(p),tick=i,original=r["reply"],ga=z["score"][1]-r["state"]["score"][1],gf=z["score"][0]-r["state"]["score"][0]))
    return out

def main():
    pairs={"development":sorted((PARENT/"development/medium/score").glob("match-*.json")),
           "fresh":sorted((PARENT/"confirmation/medium/score").glob("match-*.json")),
           "qualification":sorted(SCENARIO.parent.glob("match-*.json"))}
    summary={}
    for k,paths in pairs.items():
        with ProcessPoolExecutor(max_workers=2) as pool:rs=[e for group in pool.map(one,paths) for e in group]
        save(OUT/(k+"-events.json"),rs)
        summary[k]=dict(fixtures=len(paths),events=len(rs),games=len({r["seed"] for r in rs}),goals_against=sum(r["ga"] for r in rs),originals=Counter(r["original"] for r in rs))
    save(OUT/"chase-coverage.json",summary);print(summary)
if __name__=="__main__":main()
