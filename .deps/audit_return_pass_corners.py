"""Find own-end corners preceded by our short-pass command with no intervening confirmed owner."""
from collections import Counter
import sys

from compare_return_first_touch import OUT, SEEDS
from match_store import load_match,save


def corners(game):
    rows=game["decisions"]+[dict(state=game["final_state"])]
    for i in range(1,len(rows)):
        s=rows[i]["state"]
        if s["mode"]!="corner" or s["ball"][0]>-.9 or rows[i-1]["state"]["mode"]=="corner":continue
        conceded=False
        for row in rows[i+1:i+81]:
            z=row["state"]
            if z["score"]!=s["score"]:
                conceded=z["score"][1]>s["score"][1]
                break
            if z["possession"][0]==0 or z["mode"] not in ("corner","normal"):break
        last=None
        for j in range(i-1,max(-1,i-82),-1):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==1:break
            if z["possession"][0]==0:
                for t in range(j,max(-1,j-10),-1):
                    q=rows[t]
                    if q["state"]["possession"]!=z["possession"] or q["state"]["mode"]!="normal":break
                    if q.get("reply") in ("p","l","h","s"):
                        if q["reply"]=="p" and q["state"]["active"]==z["possession"][1]:
                            last=dict(tick=t,passer=z["possession"][1],position=q["state"]["ball"][:2])
                        break
                break
        yield dict(seed=game["seed"],corner=i,short_pass=last,goal_before_regain_within_8s=conceded)


def main(stage):
    report={}
    for level,seeds in SEEDS[stage].items():
        report[level]={}
        for mode in ("usual","move"):
            rows=[r for seed in seeds for r in corners(load_match(OUT/stage/level/mode/f"match-{seed}.json"))]
            totals=Counter(corners=len(rows),goals=sum(r["goal_before_regain_within_8s"] for r in rows),
                           pass_corners=sum(r["short_pass"] is not None for r in rows),
                           pass_corner_goals=sum(r["goal_before_regain_within_8s"] and r["short_pass"] is not None for r in rows))
            report[level][mode]=dict(totals=totals,cases=rows)
            print(level,mode,totals,flush=True)
    save(OUT/(stage+"-corners.json"),report)


if __name__=="__main__":main(sys.argv[1])
