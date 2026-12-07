"""Compare carrying the chosen recipient in context with forgetting it after the pass button."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
import subprocess
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from match_store import save
from test_two_touch_receivers import OUT,QUAL,REMEMBER


def run():
    frozen_json(OUT/"remembered-design.json",dict(prompt=REMEMBER,method="Replay the same 63 first touches. Keep "
        "the original two stages and their hosted choices identical. If Inkling requested the short pass, retain "
        "its intended receiver and heading for up to 0.7 seconds while the same player has the ball. When the "
        "usual button changes aim, ask Inkling to renew or abandon the pass. All later buttons react normally. "
        "Compare native target and actual receiving teammate, not just button presses. Evaluate new goal margin "
        "and own-half turnovers before considering full competitive matches. The fixed-direction experiment that "
        "motivated this test was mechanical. Here the hosted player chooses every optional button."))
    ps=[p for g in ("first","second") for p in sorted((QUAL/g/"usual").glob("match-*.json"))]
    cp=(ps[0].parent/"sampler-checkpoint.txt").read_text().strip()
    cache=DecisionCache(CACHE,"",cp)
    try:rows=collect(ps,"remembered",cache,OUT,str(ROOT/".deps/test_two_touch_receivers.py"))
    finally:cache.db.close()
    old={(r["seed"],r["tick"]):r for p in (OUT/"forks").glob("*.json") for r in json.loads(p.read_text())["records"]}
    assert len(old)==len(rows)==63
    stats={m:Counter() for m in ("usual","without_memory","with_memory")};usage=Counter();groups={}
    for r in rows:
        original=old[r["seed"],r["tick"]];b=original["arms"]["two_touch"];a=r["arms"]["remembered"]
        assert a["buttons"][:2]==b["buttons"][:2] and r["offer"]==original["offer"]
        for k in ("aimed","short_chosen","second_offered"):
            assert r["trace"].get(k)==original["trace"].get(k)
        usage.update(r["trace"])
        for k,arm in (("usual",original["arms"]["usual"]),("without_memory",b),("with_memory",a)):
            item=dict(n=1,gf=arm["gf"],ga=arm["ga"],own_half_loss=arm["own_half_loss"],outlet=arm["outlet"],progress=arm["progress"])
            stats[k].update(item);group="first" if r["seed"]<18965 else "second"
            groups.setdefault(group,{}).setdefault(k,Counter()).update(item)
    save(OUT/"remembered-results.json",dict(stats=stats,usage=usage,groups=groups))
    subprocess.run([str(ROOT/".football/bin/python"),__file__,"--verify"],check=True)
    print(stats,usage,flush=True)


def verify():
    from verify_two_touch_recipients import check
    (OUT/"native-remembered").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=list(chain.from_iterable(pool.map(check,sorted((OUT/"remembered").glob("seed-*.json")))))
    old=json.loads((OUT/"heading-probe.json").read_text())["arms"]["recorded"]
    assert {(r["seed"],r["tick"],r["target"]) for r in records}=={(r["seed"],r["tick"],r["target"]) for r in old}
    totals={}
    for m,rs in (("without_memory",old),("with_memory",records)):
        c=Counter()
        for r in rs:
            real=r["contact"]==4
            c.update(requests=1,kicks=real,native_target=real and r["engine_target"]==r["target"],
                     received=real and r["first_owner"]==[0,r["target"]],
                     teammate=real and r["first_owner"] is not None and r["first_owner"][0]==0)
        totals[m]=c
    save(OUT/"remembered-contacts.json",dict(stats=totals,records=records));print(totals,flush=True)


if __name__=="__main__":
    if "--verify" in sys.argv:verify()
    else:run()
