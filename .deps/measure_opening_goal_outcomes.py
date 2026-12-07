"""Decompose clean wins by the first goal of complete, matched, hard fixtures."""
from collections import Counter
from math import comb
from hashlib import sha256
import json,sys
from match_store import load_match,save
from play_first_touch_context import OUT,GROUPS,CONFIRM


def read(path):return json.loads(path.read_text())


def event(game):
    score=game["score"]
    first=next(((r["frame"],r["state"]["score"]) for r in game["decisions"] if sum(r["state"]["score"])),
               (game["frames"],score))
    side="ours" if first[1]==[1,0] else "theirs" if first[1]==[0,1] else "none"
    buttons="".join(r["reply"] for r in game["decisions"] if r["frame"]<first[0])
    return dict(seed=game["seed"],first=side,first_frame=first[0],prefix=sha256(buttons.encode()).hexdigest(),
                clean_win=score[0]>0 and score[1]==0,full_score=score)


def main():
    include_repeat="--confirmed" in sys.argv
    screen=read(OUT/"screen.json");selected=screen["selected"]
    modes=("usual",selected) if include_repeat else tuple(screen["overall"])
    groups={**GROUPS,**CONFIRM} if include_repeat else GROUPS
    totals={m:Counter() for m in modes};allrows=[]
    for g,seeds in groups.items():
        assert all((OUT/g/m/"verified-decisions.json").exists() for m in modes)
        for seed in seeds:
            row={m:event(load_match(OUT/g/m/f"match-{seed}.json")) for m in modes}
            # Menus begin only with a clean lead. The first goal must coincide in every arm.
            assert len({(e["first"],e["first_frame"],e["prefix"]) for e in row.values()})==1
            for m,e in row.items():
                totals[m]["games"]+=1
                totals[m]["scored_first" if e["first"]=="ours" else "conceded_first" if e["first"]=="theirs" else "goalless"]+=1
                if e["first"]=="ours":
                    totals[m]["kept_clean_win" if e["clean_win"] else "allowed_equalizer_or_consolation"]+=1
            allrows.append(row)
    paired={}
    for m in modes[1:]:
        gained=sum(r[m]["clean_win"] and not r["usual"]["clean_win"] for r in allrows)
        lost=sum(r["usual"]["clean_win"] and not r[m]["clean_win"] for r in allrows)
        n=gained+lost
        p=min(1,2*sum(comb(n,j) for j in range(min(gained,lost)+1))/2**n)
        paired[m]=dict(gained=gained,lost=lost,unchanged=len(allrows)-n,two_sided_paired_sign_p=round(p,4))
    out=dict(totals=totals,paired_clean_wins=paired)
    save(OUT/("pooled-opening-goals.json" if include_repeat else "screen-opening-goals.json"),out)
    print(json.dumps(out))


if __name__=="__main__":main()
