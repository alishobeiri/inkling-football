"""Compare possession after the same backward-pass reception in both full matches."""
from collections import Counter
from hashlib import sha256
import json
import sys

from compare_return_first_touch import OUT, SEEDS
from match_store import load_match, save
from return_first_touch import incoming, receive_button


def outcomes(game):
    rows=game["decisions"]+[dict(state=game["final_state"])]
    result={}
    for i,r in enumerate(rows[:-1]):
        if incoming(rows,i) is None or receive_button(r["state"],"move") is None:
            continue
        mark=sha256(json.dumps(r["state"],sort_keys=True).encode()).hexdigest()
        end="full_time"
        for t in range(i+1,min(i+61,len(rows))):
            s=rows[t]["state"]
            if s["score"]!=r["state"]["score"]:
                end="scored" if s["score"][0]>r["state"]["score"][0] else "conceded"
                break
            if s["mode"]!="normal":
                end="stoppage"
                break
            if s["possession"][0]==1:
                end="lost"
                break
            if t==i+60:end="no_loss"
        # A long ball can still be free at six seconds and then be intercepted in our box.
        danger = False
        opponent = None
        for t in range(i+1,min(i+151,len(rows))):
            z=rows[t]["state"]
            if z["score"]!=r["state"]["score"] or z["mode"]!="normal":break
            if z["possession"][0]==1:
                x,y=z["ball"][:2]
                opponent=dict(ticks=t-i,goal_line_metres=round((1+x)*54.4,2),lateral_metres=round(y*83.6,2))
                danger=(1+x)*54.4<=16.5 and abs(y)*83.6<=20.16
                break
        following_goal=None
        first_restart=None
        for t in range(i+1,min(i+151,len(rows))):
            z=rows[t]["state"]
            if z["score"]!=r["state"]["score"]:
                following_goal="for" if z["score"][0]>r["state"]["score"][0] else "against"
                break
            if first_restart is None and z["mode"]!="normal":first_restart=z["mode"]
        result[i,mark]=dict(button=r["reply"],six_seconds=end,opponent=opponent,box_loss=danger,
                            first_restart=first_restart,next_goal_including_restarts=following_goal)
    return result


def main(stage):
    report={}
    for level,seeds in SEEDS[stage].items():
        counts=Counter()
        cases=[]
        for seed in seeds:
            paired=[outcomes(load_match(OUT/stage/level/m/f"match-{seed}.json")) for m in ("usual","move")]
            a,b=paired
            for k in sorted(a.keys()&b.keys()):
                old,new=a[k],b[k]
                counts["same_positions"]+=1
                if old["button"]==new["button"]:continue
                counts["changed"]+=1
                for mode,outcome in (("usual",old),("move",new)):
                    counts[mode+"_lost"]+=outcome["six_seconds"]=="lost"
                    counts[mode+"_box_loss"]+=outcome["box_loss"]
                    counts[mode+"_conceded_15s_including_restarts"]+=outcome["next_goal_including_restarts"]=="against"
                cases.append(dict(seed=seed,tick=k[0],usual=old,move=new))
        report[level]=dict(counts=counts,cases=cases)
        print(level,counts,flush=True)
    save(OUT/(stage+"-receipts.json"),report)


if __name__=="__main__":main(sys.argv[1])
