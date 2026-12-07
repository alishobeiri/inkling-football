"""Check state-dependent early passing and sprint release with the actual hosted player."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from dotenv import load_dotenv
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache
from fit_precontact_buttons import metrics
from lead_contact_policy import menu
from match_store import load_match,save
from probe_precontact_buttons import OUT as NATIVE,files
from test_receipt_outlet_matches import player

OUT=NATIVE/"hosted"
BUTTONS=("p","R")


def check(job):
    group,path,cache=job;dest=OUT/group/path.name
    if dest.exists():return
    game=load_match(path);rows=game["decisions"];records=[]
    for r in json.loads((NATIVE/group/path.name).read_text())["records"]:
        choices={}
        for k in BUTTONS:
            if k not in r["opts"]:continue
            offer=menu(rows,r["tick"],r["usual"],dict(kind="button",button=k,region="all"))
            assert offer
            msgs,tag=offer
            action=cache.choose(msgs[1]["content"],msgs[0]["content"])
            assert action in (r["usual"],tag["move"])
            choices[k]=action
        records.append(dict(tick=r["tick"],choices=choices))
    save(dest,records)


def summarize(group):
    pairs={k:[] for k in ("usual",*BUTTONS)}
    for path in files()[group]:
        data=json.loads((NATIVE/group/path.name).read_text())["records"]
        chosen=json.loads((OUT/group/path.name).read_text())
        for r,item in zip(data,chosen,strict=True):
            assert r["tick"]==item["tick"]
            for k in pairs:pairs[k].append((r,item["choices"].get(k,r["usual"])))
    return {k:metrics(v) for k,v in pairs.items()}


def passed(a,b):
    return (b["changes"]>=5 and b["gf"]>=a["gf"] and b["ga"]<=a["ga"] and b["teammate"]>a["teammate"]
            and b["own"]>=.95*a["own"] and b["box"]<=a["box"])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True);load_dotenv(ROOT/".env")
    frozen_json(OUT/"design.json",dict(method="After the fixed extra buttons failed to qualify, evaluate whether the hosted "
        "player can use the opponent position and the availability of a projected onside outlet to choose when to pass "
        "early or release sprint. For this pass-focused question measure the next teammate, eight-second goals, opponent "
        "box time and possession exposure. Require at least five changed buttons, more teammate receipts, no loss of goals "
        "scored, no extra concessions or box time, and at least 95 percent of original possession ticks in both samples."))
    cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
    try:
        for g in ("development","validation"):
            (OUT/g).mkdir(exist_ok=True)
            with ThreadPoolExecutor(5) as pool:list(pool.map(check,[(g,p,cache) for p in files()[g]]))
            d=summarize(g);save(OUT/(g+".json"),d)
            if g=="development":
                eligible=[k for k in BUTTONS if passed(d["usual"],d[k])]
                selected=max(eligible,key=lambda k:d[k]["teammate"]) if eligible else None
                frozen_json(OUT/"first-selection.json",dict(selected=selected))
            else:save(OUT/"decision.json",dict(selected=selected,qualified=bool(selected and passed(d["usual"],d[selected]))))
            print(g,d,flush=True)
    finally:cache.db.close()
