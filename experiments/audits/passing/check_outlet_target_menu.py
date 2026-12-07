"""Test whether describing two plausible recipients helps the player choose a better outlet."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

from audit_first_hard_concessions import folders
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match,save
from passing_target_comparison import read,prompt
from test_receipt_outlet_matches import STUDY,player
from collect_reactive_outlets import OUT as FORKS
from fit_reactive_outlet_policy import shaped


if __name__=="__main__":
    dest=STUDY/"destinations"
    frozen_json(dest/"menu-design.json",dict(method="Replace only the single projected recipient paragraph in Fable's menu "
        "with the conditional probabilities and geometry for the top two native kick targets. Show one only above 80 percent. "
        "Compare actual choices on the same reactive validation branches. Advance on changed choices, fewer concessions "
        "than the single-target menu, and at least as much net scoring as that menu and the incumbent."))
    while not (STUDY/"held-menus.json").exists():time.sleep(2)
    prior=json.loads((STUDY/"held-menus.json").read_text());ref={(r["seed"],r["tick"]):r for r in prior["matches"]}
    folder=player("destinations")
    cfg=json.loads((folder/"features.json").read_text())["passing_target_comparison"]
    cache=DecisionCache(CACHE,"",(folder/"sampler-checkpoint.txt").read_text().strip())
    value=json.loads((STUDY/"field-value.json").read_text())
    def one(p):
        g=load_match(p);records=json.loads((FORKS/"recent"/p.name.replace("match-","seed-")).read_text())["records"];out=[]
        for r in records:
            bef=ref[r["seed"],r["tick"]];k=r["usual"];text,tag=read(g["decisions"],r["tick"],k,cfg)
            if tag:
                a,b=prompt(cfg,tag,text);k=cache.choose(b["content"],a["content"])
            outcome=r["arms"]["pass" if k=="p" else "usual"]
            out.append(dict(seed=r["seed"],tick=r["tick"],original=r["usual"],coached=bef["answers"]["coached"],
                            chosen=k,text=text,gf=outcome["gf"],ga=outcome["ga"],reward=shaped(outcome,value)))
        return out
    try:
        paths=[p for d in folders()["recent"] for p in sorted(d.glob("match-*.json"))]
        with ThreadPoolExecutor(max_workers=5) as pool:rs=[r for batch in pool.map(one,paths) for r in batch]
    finally:cache.db.close()
    stats=Counter()
    for r in rs:stats.update(n=1,changed=r["coached"]!=r["chosen"],gf=r["gf"],ga=r["ga"],reward=r["reward"])
    a=prior["stats"]["coached"];u=prior["stats"]["usual"]
    passed=bool(stats["changed"] and stats["ga"]<a["ga"] and stats["gf"]-stats["ga"]>=max(a["gf"]-a["ga"],u["gf"]-u["ga"]))
    save(dest/"menu-results.json",dict(passed=passed,measured=stats,coached=a,usual=u,rows=rs))
    print("Candidate recipients",stats,"advance",passed,flush=True)
