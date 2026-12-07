"""Measure if the short pass actually reached the onside support player named in the prompt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import re
import sys
from compare_onside_support import OUT
from match_store import load_match,save
from onside_support import briefing
from player_context import messages_at
from review_loft_concessions import origin

def measure(path):
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    mode=path.parent.name;level=path.parents[1].name
    refs_path=path.parents[2]/"referee"/f"{level}-{mode}-{path.name}"
    refs={e["decision"] for e in json.loads(refs_path.read_text())["offsides"] if e["awarded_to"]==1}
    c=Counter(matches=1,our_offsides=len(refs)); examples=[]
    for i,row in enumerate(rows):
        s=row["state"]
        if i and s["score"][1]>rows[i-1]["state"]["score"][1]:
            o=origin(rows,i)
            if o["kind"]=="free_kick":
                j=o["tick"]
                while j and rows[j-1]["state"]["mode"]=="free_kick":j-=1
                if j-1 in refs:c["goals_from_offside_restart"]+=1
        if i==len(rows)-1 or mode=="usual":continue
        cue=briefing(g,i)
        if not cue:continue
        if messages_at(g,i)[-1]["content"]!=cue[0]:continue
        text=cue[0]
        if text.startswith("You have turned"):
            c["followup_shown"]+=1
        turn=re.search(r"([1-9])=turn toward onside support #(\d+)",text)
        if turn and row["reply"]==turn[1]:
            c["turns_chosen"]+=1
        if row["reply"]!="p":continue
        target=re.search(r"support #(\d+)",text,re.I)
        if not target:continue
        if "p=play to onside support" not in text and not text.startswith("You have turned"):continue
        n=int(target[1])
        c["targeted_short_passes"]+=1
        result="unresolved"
        for b in rows[i+1:i+41]:
            z=b["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"]:break
            if z["possession"][0]==1:result="intercepted";break
            if z["possession"][0]==0 and z["possession"][1]!=s["active"]:
                result="named_teammate" if z["possession"][1]==n else "other_teammate";break
        c[result]+=1
        if len(examples)<3:examples.append(dict(tick=i,receiver=n,outcome=result))
    return level,mode,dict(seed=g["seed"],stats=c,examples=examples)

if __name__=="__main__":
    folder=Path(sys.argv[1]) if len(sys.argv)>1 and Path(sys.argv[1]).is_dir() else OUT/sys.argv[1]
    groups={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for level,mode,r in pool.map(measure,sorted(folder.glob("*/*/match-*.json"))):
            groups.setdefault(level,{}).setdefault(mode,[]).append(r)
    result={l:{m:dict(totals=dict(sum((Counter(r["stats"]) for r in rs),Counter())),records=rs)
                 for m,rs in modes.items()} for l,modes in groups.items()}
    save(folder/"support-outcomes.json",result)
    for l,modes in result.items():print(l,{m:v["totals"] for m,v in modes.items()},flush=True)
