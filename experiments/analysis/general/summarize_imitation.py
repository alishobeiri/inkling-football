"""Compare full medium matches from the hosted model to its original tactics and to training diagnostics."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from match_analysis import goal_rates,score_totals
from match_store import load_match,save
from crossing_play import crossing_stats
from passing_reward import passing_stats

RUN=ROOT/"runs/tinker-imitation"


def summarize(folder,seeds,detailed):
    paths=[folder/f"match-{seed}.json" for seed in seeds]
    if not all(p.is_file() for p in paths):return
    scores=[];actions=Counter();passes=Counter();crosses=Counter()
    for seed,p in zip(seeds,paths):
        g=load_match(p)
        assert g["seed"]==seed and g["frames"]==3001 and g["finished"]
        scores.append(g["score"])
        if detailed:
            passes.update(passing_stats(g))
            crosses.update(crossing_stats(g))
            for row in g["decisions"]:
                s=row["state"]
                if s["possession"]==[0,s["active"]] and s["mode"]=="normal":
                    actions[row["action"]]+=1
    stats=score_totals(scores)
    return dict(policy=str(folder.relative_to(ROOT)),matches=len(scores),stats=stats,**goal_rates(stats),
                scores=dict(zip(seeds,scores)),on_ball_controls=actions,passing=passes,crossing=crosses)


if __name__=="__main__":
    design=json.loads((RUN/"evaluation-design.json").read_text())
    seeds=design["medium_development"]
    base=summarize(ROOT/"runs/tinker-football/base",seeds,True)
    rows=[]
    for meta in sorted(RUN.rglob("settings.json")):
        cfg=json.loads(meta.read_text())
        if cfg["scenario"]!="11_vs_11_stochastic":continue
        result=summarize(meta.parent,seeds,True)
        if result:rows.append(result)
    rows.sort(key=lambda r:r["goal_difference_per_match"],reverse=True)
    save(RUN/"results.json",dict(difficulty="medium",seeds=seeds,reference=base,hosted_inkling=rows,
                                  order="average goals scored minus average goals conceded"))
    for p in [base,*rows]:
        s=p["stats"]
        print(p["policy"],s["goals_for"],s["goals_against"],s["wins"],s["draws"],s["losses"],s["clean_wins"])
