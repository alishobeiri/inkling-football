"""Score the hosted one-token choice against native outcomes at the exact observed decision."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import json,sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from fit_lead_receptions import base,totals
from lead_contact_policy import menu
from match_store import load_match,save
from probe_lead_receptions import OUT as STUDY,files
from test_receipt_outlet_matches import player

OUT=STUDY/"hosted-rank"
CONFIGS={"meet":dict(kind="direction",phase="both",method="meet"),
         "three":dict(kind="direction",phase="both",method="menu")}


def design():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(configs=CONFIGS,method="At each preselected native snapshot, present either the original "
        "button and the movement to the contact point, or also offer the direction that shields the next touch. Have hosted "
        "Inkling choose its one displayed button. Score that choice with the paired native rollout. Select the prompt on "
        "development by return with no extra goals against. Verify independent goal difference, secure recoveries and "
        "return. Full-match tests will measure the effect of reacting after the opening choice."))


def collect(arg):
    g,path,cache=arg
    dest=OUT/g/path.name
    if dest.exists():return
    game=load_match(path);rows=game["decisions"]
    native=json.loads((STUDY/g/path.name).read_text())["records"];results=[]
    for r in native:
        t=r["tick"];key=r["usual"];chosen={};offs={}
        for name,cfg in CONFIGS.items():
            offer=menu(rows,t,key,cfg);button=key
            if offer:
                msgs,tag=offer
                button=cache.choose(msgs[1]["content"],msgs[0]["content"])
                assert button in tag["options"]
            offs[name]=bool(offer);chosen[name]=button
        results.append(dict(seed=r["seed"],tick=t,chosen=chosen,offered=offs))
    save(dest,results)


def summary(group):
    pairs={m:[] for m in ("usual",*CONFIGS)}
    offered=Counter();changed=Counter()
    for path in files()[group]:
        obs=json.loads((STUDY/group/path.name).read_text())["records"]
        choices=json.loads((OUT/group/path.name).read_text())
        for r,item in zip(obs,choices,strict=True):
            assert r["tick"]==item["tick"] and r["seed"]==item["seed"]
            for m in pairs:
                key=item["chosen"].get(m,r["usual"])
                pairs[m].append((r,key))
                offered[m]+=item["offered"].get(m,False)
                changed[m]+=key!=r["usual"]
    return dict(stats={m:totals(rs) for m,rs in pairs.items()},offered=offered,changed=changed)


def run(group):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");design();(OUT/group).mkdir(exist_ok=True)
    cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(8) as pool:list(pool.map(collect,[(group,p,cache) for p in files()[group]]))
    finally:cache.db.close()
    result=summary(group);save(OUT/(group+".json"),result)
    print(group,result,flush=True)


if __name__=="__main__":
    for g in sys.argv[1:] or ("development","validation"):
        run(g)
        if g=="development":
            stats=summary(g)["stats"];usual=stats["usual"]
            candidates=[m for m in CONFIGS if stats[m]["ga"]<=usual["ga"] and stats[m]["return_sum"]>usual["return_sum"]]
            selected=max(candidates,key=lambda m:stats[m]["return_sum"]) if candidates else None
            frozen_json(OUT/"development-choice.json",dict(selected=selected))
        if g=="validation":
            selected=json.loads((OUT/"development-choice.json").read_text())["selected"]
            stats=summary(g)["stats"];usual=stats["usual"];other=stats.get(selected)
            passed=bool(other and other["return_sum"]>usual["return_sum"] and other["ga"]<=usual["ga"]
                        and (other["secure"]>usual["secure"] or other["gf"]-other["ga"]>usual["gf"]-usual["ga"]))
            save(OUT/"decision.json",dict(selected=selected,qualified=passed))
            print("Qualified",selected,passed,flush=True)
