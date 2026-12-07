"""Check the sampler actually served to matches against the frozen untrained two-button policy."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from collect_reactive_outlets import OUT as FORKS
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_reactive_outlet_policy import shaped
from match_store import save
from receipt_outlet import SYSTEM
from test_receipt_outlet_matches import STUDY


if __name__=="__main__":
    folder=STUDY/"adapter"
    old=json.loads((STUDY/"held-menus.json").read_text())["matches"]
    rows={(r["seed"],r["tick"]):r for p in (FORKS/"recent").glob("seed-*.json")
          for r in json.loads(p.read_text())["records"]}
    field=json.loads((STUDY/"field-value.json").read_text())
    cache=DecisionCache(CACHE,"",(folder/"sampler-checkpoint.txt").read_text().strip())
    def ask(r):
        text=r["menus"].get("geometry")
        if text is None:return None
        k=cache.choose(text,SYSTEM)
        assert k in (r["original"],"p")
        record=rows[r["seed"],r["tick"]]
        def result(key):
            a=record["arms"]["pass" if key=="p" else "usual"]
            return dict(gf=a["gf"],ga=a["ga"],own_half_loss=a["own_half_loss"],outlet=a["outlet"],reward=shaped(a,field))
        return dict(seed=r["seed"],tick=r["tick"],before=r["answers"]["geometry"],after=k,original=r["original"],
                    old=result(r["answers"]["geometry"]),trained=result(k),usual=result(r["original"]))
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:rs=[r for r in pool.map(ask,old) if r]
    finally:cache.db.close()
    stats={}
    for k in ("old","trained","usual"):
        c=Counter()
        for r in rs:c.update(r[k])
        stats[k]=c
    changed=sum(r["before"]!=r["after"] for r in rs);a,b=stats["old"],stats["trained"]
    margin=(b["gf"]-b["ga"])-(a["gf"]-a["ga"])
    passed=bool(changed and b["ga"]<=a["ga"] and (margin>0 or
                (margin==0 and b["reward"]>a["reward"] and b["own_half_loss"]<a["own_half_loss"])))
    save(folder/"held-served.json",dict(passed=passed,changed=changed,n=len(rs),stats=stats,matches=rs))
    print("Served specialist",len(rs),changed,stats,"advance",passed,flush=True)
