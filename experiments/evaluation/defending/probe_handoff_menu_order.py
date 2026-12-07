"""Check whether the frozen player follows the handoff geometry or just selects the first button."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from dotenv import load_dotenv
from compare_clean_defenses import OUT, ROOT
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from handoff_press_read import opening,briefing,SYSTEM
from match_store import load_match,save
from phase_controls import prompt_keys
from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX,menu_orders

def run():
    root=OUT/"development/medium/read"
    samples={}
    for path in sorted(root.glob("match-*.json")):
        g=load_match(path)
        for i,row in enumerate(g["decisions"]):
            f=opening(g["decisions"],i)
            if not f:continue
            group=("close_with_cover" if f["gap"]<=2.5 and f["covers"] and f["gap"]+1.5<f["other"] else
                   "exposed_or_second" if f["gap"]>=3 and (f["covers"]==0 or f["other"]+1.5<f["gap"]) else "mixed")
            obs=briefing(g,i)[0];key=(group,obs)
            if key not in samples:
                samples[key]=dict(group=group,text=obs,original=row["reply"],representative_seed=g["seed"],tick=i,n=0)
            else:assert samples[key]["original"]==row["reply"]
            samples[key]["n"]+=1
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(root/"sampler-checkpoint.txt").read_text().strip())
    def query(x):
        s=x["text"]
        options=menu_orders(s,prompt_keys(SYSTEM))
        rev=next(v for v in options if v!=s)
        assert cache.choose(s,SYSTEM)==x["original"]
        return dict(x,reverse=cache.choose(rev,SYSTEM),balanced=cache.choose(s,SYSTEM.removesuffix(MENU_SUFFIX)+BALANCED_SUFFIX))
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(query,samples.values()))
    finally:cache.db.close()
    counts={}
    for group in ("all","close_with_cover","exposed_or_second","mixed"):
        rs=[r for r in results if group=="all" or r["group"]==group]
        counts[group]=dict(n=sum(r["n"] for r in rs),unique=len(rs),
            **{k+"_press":sum(r["n"] for r in rs if r[k]=="c") for k in ("original","reverse","balanced")})
    save(OUT/"reversed-menus.json",dict(method="Replay every distinct two-button prompt from the 20 development games with the labels reversed, then rank the two native keys by their mean hosted single-token log probability across both orders. Counts are weighted by the number of times the same prompt appeared.",counts=counts,records=results))
    print(counts,flush=True)
if __name__=="__main__":run()
