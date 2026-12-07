"""Replay the listed choices at the last turn before a named short pass is released."""
from concurrent.futures import ThreadPoolExecutor
import json
from dotenv import load_dotenv
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from compare_passing_target_matches import OUT as FULL
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from passing_target_comparison import read
from player_context import messages_at

OUT=FULL/"named-pass-steering"
DIRECTIONS=dict(zip("63214789",("right","down-right","down","down-left","left","up-left","up","up-right")))


def extract(path):
    g=load_match(path);rs=g["decisions"];base=g["features"]["passing_target_comparison"]
    es=[]
    for i,r in enumerate(rs):
        tag=r.get("target_comparison",{});j=tag.get("follows");key=tag.get("original")
        if j is None or i<j+2 or key not in DIRECTIONS or rs[j+1]["reply"]!="p":continue
        before,new=read(rs,i,key,base)
        if new!=tag or "through contact" not in before:continue
        aim=rs[j]["reply"];shirt=rs[j]["target_comparison"]["options"][aim]
        text=(f"Your short pass for #{shirt} was requested {(i-j-1)/10:.1f} s ago. "
              f"The ball is still with @. {aim}=keep the pass aimed {DIRECTIONS[aim]} for #{shirt} | "
              f"{key}=steer the pending pass {DIRECTIONS[key]}, which may send it to a different player")
        old=messages_at(g,i)
        es.append(dict(seed=g["seed"],tick=i,start=j,system=base["system"],before=old[1]["content"],after=text,
                       actual=r["reply"],aim=rs[j]["reply"],original=key))
    return es


def run(stage):
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Use every archived decision that explicitly compares continuing a named pass with another movement direction after the short button was already pressed. Keep the same state, frozen player, option order and buttons. Verify the recorded reply from its original prompt, then ask with the consequence of changing aim made explicit. This is a decision replay, not a claim about executed kicks or scores."))
    root=FULL/stage/"medium/ranked";paths=sorted(root.glob("match-*.json"));assert len(paths)==20
    es=[e for p in paths for e in extract(p)]
    cache=DecisionCache(CACHE,"",(root/"sampler-checkpoint.txt").read_text().strip())
    def ask(e):
        assert cache.choose(e["before"],e["system"])==e["actual"]
        e["choice"]=cache.choose(e["after"],e["system"]);return e
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:rs=list(pool.map(ask,es))
    finally:cache.db.close()
    counts=dict(states=len(rs),passes=len({(v["seed"],v["start"]) for v in rs}),
                originally_kept=sum(v["actual"]==v["aim"] for v in rs),
                now_kept=sum(v["choice"]==v["aim"] for v in rs),changed=sum(v["actual"]!=v["choice"] for v in rs))
    save(OUT/(stage+".json"),dict(counts=counts,events=rs));print(stage,counts)


if __name__=="__main__":
    import sys
    run(sys.argv[1])
