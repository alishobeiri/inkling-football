"""Test the frozen square-pass value estimate on the new current-player hard matches."""
from collections import Counter
import json
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from estimate_attacking_touch import OUT as MODEL, geometry, prediction
from evaluate_inkling import DecisionCache
from find_scoreless_square_passes import OUT as SQUARE, samples
from match_store import load_match, save
from qualify_inkling import file_hash
from test_contact_refresh import OUT as TRIAL, STAGES


def main(stage):
    group="prospective-"+stage
    out=SQUARE/group
    out.mkdir(exist_ok=True)
    start=STAGES[stage]
    head=json.loads((MODEL/"models.json").read_text())["body_and_defenders"]
    frozen_json(out/"design.json",dict(seeds=list(range(start,start+40)),model_sha256=file_hash(MODEL/"models.json"),
        method="Use the frozen 0.6 delivery discount and both learned control values in forty fresh hard matches. Identify valid square-pass options using only current game state, sample as in the original study. Compare actual subsequent goals in the next nine seconds for recorded play, every square-pass offer, and only positive estimated value offers. Inspect actual first receivers. The states were never used in the model or threshold development."))
    paths={};records=[];offers={}
    for index in range(40):
        seed=start+index;folder=TRIAL/(stage+("-a" if index<20 else "-b"))/"current"
        verified=json.loads((folder/"verified-decisions.json").read_text())
        assert any(r["seed"]==seed and r["verified_decisions"]==3001 for r in verified)
        path=folder/f"match-{seed}.json";g=load_match(path)
        for i,f in sorted(samples(g).items()):
            s=g["decisions"][i]["state"]
            v=prediction(head,geometry(s,s["active"]))
            v2=prediction(head,geometry(s,f["target"],5))
            records.append(dict(seed=seed,tick=i,original=g["decisions"][i]["reply"],**f))
            offers[seed,i]=dict(passer=float(v),receiver=float(v2),use=bool(.6*v2>v))
            paths[seed]=path
    frozen_json(out/"opportunities.json",{group:dict(records=records)})
    profile=TRIAL/(stage+"-a")/"current"
    cache=DecisionCache(CACHE,"",(profile/"sampler-checkpoint.txt").read_text().strip())
    cfg=json.loads((profile/"features.json").read_text())["passing_target_comparison"]
    for feature in ("hard_defense_rl","receipt_outlet"):
        if sampler:=cfg.get(feature,{}).get("sampler"):
            system=cfg[feature+"_system"]
            cache.specialists[system]=DecisionCache(cache.path,system,sampler)
    try:
        results=collect(list(paths.values()),group,cache,out,str(ROOT/".deps/replay_scoreless_square_passes.py"))
    finally:
        for extra in cache.specialists.values():extra.db.close()
        cache.db.close()
    stats={m:Counter() for m in ("current","every_square","positive_value")};allrows=[]
    assert len(results)==len(offers)
    for r in results:
        forecast=offers[r["seed"],r["tick"]];selected=forecast["use"]
        for m,arm in (("current","recorded"),("every_square","hosted"),("positive_value","hosted" if selected else "recorded")):
            y=r["arms"][arm]
            stats[m].update(n=1,gf=y["gf"],ga=y["ga"],target=y["target_first"],offered=(arm=="hosted"))
        allrows.append(dict(seed=r["seed"],tick=r["tick"],**forecast))
    save(out/"report.json",dict(totals=stats,fixtures_with_options=len(paths),forecasts=allrows))
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
