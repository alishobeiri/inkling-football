"""Check what really leaves the boot when a new forward pass overlaps an earlier kick request."""
from bisect import bisect_left
from collections import Counter
import sys

from match_store import load_match,save
from pending_outlet_read import existing_request
from play_crowded_warning import read
from play_outlet_each_reception import OUT

KICKS={"p":"short pass","l":"long pass","h":"high pass","s":"shot"}


def main(stage):
    stats={};examples=[]
    paths=sorted(OUT.glob(stage+"-*/value/match-*.json"))
    assert len(paths)==40
    for p in paths:
        game=load_match(p);rows=game["decisions"]
        physical=read(p.parent/"physical-contacts"/p.name);contacts=physical["touches"]
        ticks=[z["tick"] for z in contacts]
        for i,r in enumerate(rows):
            tag=r.get("forward_pass_value")
            if not tag or r["reply"]!="h":continue
            existing=existing_request(rows,i);kind="recent_kick" if existing else "free_touch"
            counts=stats.setdefault(kind,Counter());counts["requests"]+=1
            s=r["state"];n=s["active"];finish=min(len(rows)-1,i+15)
            for t in range(i+1,finish+1):
                if rows[t]["state"]["mode"]!="normal" or rows[t]["state"]["score"]!=s["score"]:
                    finish=t-1;break
            result="no_kick";next_touch=None;actual_target=None
            for j in range(bisect_left(ticks,i),len(ticks)):
                e=contacts[j]
                if e["tick"]>finish or e["team"] or e["shirt"]!=n:break
                if e["type"]!="kicked" or e["action"] not in (*KICKS.values(),"header"):continue
                result=e["action"];actual_target=e.get("targets",[None,None,None])[-1]
                for z in contacts[j+1:]:
                    if z["tick"]>min(len(rows)-1,i+60):break
                    if z["team"] or z["shirt"]!=n:
                        if all(row["state"]["mode"]=="normal" and row["state"]["score"]==s["score"] for row in rows[i+1:z["tick"]+1]):
                            next_touch=[z["team"],z["shirt"]]
                        break
                break
            counts[result]+=1
            if next_touch:
                counts["teammate_next" if next_touch[0]==0 else "opponent_next"]+=1
            if result=="high pass" and next_touch and next_touch[0]==0:counts["high_pass_reached_teammate"]+=1
            if existing and existing["button"]!="h" and result==KICKS[existing["button"]]:
                counts["earlier_different_kick_executed"]+=1
            examples.append(dict(seed=game["seed"],tick=i,shirt=n,previous=existing,forecast=tag["receiver"],
                                 actual_kick=result,target_at_release=actual_target,next_touch=next_touch))
    save(OUT/(stage+"-pending-kicks.json"),dict(groups=stats,events=examples));print(stats,flush=True)


if __name__=="__main__":main(sys.argv[1])
