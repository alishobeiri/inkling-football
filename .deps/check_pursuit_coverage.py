"""Measure the coverage of the pursuit cue in frozen traces before running full matches."""
from collections import Counter
from audit_hard_final_pass import HARD,MEDIUM,NEW,OUT
from dribble_pursuit import briefing,SYSTEM
from match_store import load_match,save
from sampling_protocol import MENU_SUFFIX

def run():
    results={}
    for name,dirs in (("hard",(HARD,NEW/"hard/usual")),("medium",(MEDIUM,NEW/"medium/usual"))):
        cs={}
        for mode in ("meet","block"):
            counts=Counter()
            for d in dirs:
                for p in sorted(d.glob("match-*.json")):
                    g=load_match(p);rows=g["decisions"]
                    g["features"]["dribble_pursuit"]=dict(mode=mode,system=SYSTEM+MENU_SUFFIX)
                    goals=[j for j in range(1,len(rows)) if rows[j]["state"]["score"][1]>rows[j-1]["state"]["score"][1]]
                    cues=[i for i,r in enumerate(rows) if briefing(g,i)]
                    counts["frames"]+=len(cues)
                    counts["goals"]+=len(goals)
                    for j in goals:
                        for i in reversed(range(max(0,j-75),j)):
                            s=rows[i]["state"]
                            if s["mode"]!="normal" or s["possession"][0]==0:break
                            if i in cues:
                                counts["scoring_spells_with_cue"]+=1
                                break
            cs[mode]=counts
            print(name,mode,counts,flush=True)
        results[name]=cs
    save(OUT/"pursuit-coverage.json",results)

if __name__=="__main__":run()
