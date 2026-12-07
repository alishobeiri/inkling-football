"""Audit both matched policies for clean wins, possession retention and the first goal conceded."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import comb
import sys

from confirm_spaced_clean_results import OUT
from match_analysis import score_totals
from match_store import load_match,save
from passing_reward import passing_stats
from play_crowded_warning import read
from review_loft_concessions import origin


def profile(path):
    g=load_match(path);rows=[*g["decisions"],dict(state=g["final_state"])]
    assert g["finished"] and len(rows)==3002
    passes=passing_stats(g,track_retention=True)
    kinds=Counter();first=None
    for i in range(1,len(rows)):
        s=rows[i-1]["state"]
        if rows[i]["state"]["score"][1]==s["score"][1]:continue
        ev=origin(rows,i);kind=ev["kind"];kinds[kind]+=1
        if first is None:
            first=dict(kind=kind,minute=round(i*90/3000,1),gf=s["score"][0],
                       seconds_from_origin=round((i-ev["tick"])/10,1))
    return dict(seed=g["seed"],score=g["score"],passes=passes,first=first,kinds=kinds)


def paired_changes(rows_a,rows_b,metric):
    diffs=[metric(b["score"])-metric(a["score"]) for a,b in zip(rows_a,rows_b,strict=True)]
    up=sum(x>0 for x in diffs);down=sum(x<0 for x in diffs);n=up+down
    p=min(1.,2*sum(comb(n,k) for k in range(min(up,down)+1))/2**n)
    return dict(gained=up,lost=down,unchanged=len(diffs)-n,paired_two_sided_sign_p=p)


def summarize(rows):
    passes=Counter();retained=Counter();first=Counter();all_goals=Counter();phase=Counter()
    for r in rows:
        passing=r["passes"]
        passes.update({k:passing[k] for k in ("attempts","completed","intercepted","progressive","advancing_one_twos")})
        for d in passing["after_receipt"].values():retained.update(d)
        if r["first"]:
            x=r["first"];first[x["kind"]]+=1;phase["level" if not x["gf"] else "leading"]+=1
        all_goals.update(r["kinds"])
    return dict(result=score_totals([r["score"] for r in rows]),passes=passes,retention=retained,
                first_goal_origins=first,score_before_first_concession=phase,all_goal_origins=all_goals)


def main(stages):
    data={a:[] for a in ("current","warning")}
    with ProcessPoolExecutor(3) as pool:
        for stage in stages:
            check=read(OUT/(stage+".json"))
            for arm in data:
                paths=sorted(OUT.glob(stage+"-*/"+arm+"/match-*.json"))
                assert len(paths)==40
                items=list(pool.map(profile,paths))
                assert [r["score"] for r in items]==check["scores"][arm]
                data[arm].extend(items)
    a,b=data.values()
    assert [r["seed"] for r in a]==[r["seed"] for r in b]
    result={k:summarize(items) for k,items in data.items()}
    result["paired"]=dict(clean_wins=paired_changes(a,b,lambda s:int(s[0]>0 and s[1]==0)),
                          wins=paired_changes(a,b,lambda s:int(s[0]>s[1])))
    save(OUT/("review-"+"-".join(stages)+".json"),result)
    print(result,flush=True)


if __name__=="__main__":main(sys.argv[1:])
