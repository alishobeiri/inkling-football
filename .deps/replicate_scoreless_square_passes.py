"""Independently estimate the square pass's scoring return on 160 additional hard fixtures."""
from collections import Counter
import json

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE, ROOT
from evaluate_inkling import DecisionCache
from find_scoreless_square_passes import OUT as STUDY, samples
from match_store import load_match, save
from play_first_touch_context import source
from qualify_inkling import file_hash
from test_contact_refresh import LEDGER

OUT=STUDY/"independent"


def main():
    OUT.mkdir(exist_ok=True)
    base=source("usual")
    sha=file_hash(base/"features.json")
    refs={}
    for verified in sorted(LEDGER.rglob("verified-decisions.json")):
        d=verified.parent
        if not (d/"features.json").is_file() or file_hash(d/"features.json")!=sha:
            continue
        assert file_hash(d/"sampler-checkpoint.txt")==file_hash(base/"sampler-checkpoint.txt")
        if json.loads((d/"settings.json").read_text())["scenario"]!="11_vs_11_hard_stochastic":
            continue
        records=json.loads(verified.read_text())
        for r in records:
            if r["seed"]<19145 and r["verified_decisions"]==3001:
                refs.setdefault(r["seed"],d/f"match-{r['seed']}.json")
    seeds=sorted(refs)[-160:]
    assert len(seeds)==160
    groups={f"additional-{i+1}":seeds[i*80:(i+1)*80] for i in range(2)}
    frozen_json(OUT/"design.json",dict(groups=groups,baseline_features=sha,
        method="After more named receipts but a non-replicating goal gain in the original 28 attacks, use the identical frozen prompt and geometry without modification. Take the latest 160 earlier distinct full hard fixtures verified against exactly the same player at 0-0, ordered by seed and split into two blocks of 80. No overlap with the development or fresh match comparison. Compare nine-second reactive rollouts. For a full-match test require a strict increase in goals and named receipts in both blocks with no more concessions in either. Report all blocks and all outcomes."))
    opportunities={}
    for group,ss in groups.items():
        entries=[]
        for seed in ss:
            game=load_match(refs[seed])
            for i,f in sorted(samples(game).items()):
                entries.append(dict(seed=seed,tick=i,original=game["decisions"][i]["reply"],**f))
        opportunities[group]=dict(records=entries)
    frozen_json(OUT/"opportunities.json",opportunities)
    cache=DecisionCache(CACHE,"",(base/"sampler-checkpoint.txt").read_text().strip())
    cfg=json.loads((base/"features.json").read_text())["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if sampler:=cfg.get(k,{}).get("sampler"):
            system=cfg[k+"_system"]
            cache.specialists[system]=DecisionCache(cache.path,system,sampler)
    reports={}
    try:
        for group in groups:
            entries=opportunities[group]["records"]; paths=[refs[s] for s in sorted({e["seed"] for e in entries})]
            rows=collect(paths,group,cache,OUT,str(ROOT/".deps/replay_scoreless_square_passes.py"))
            assert sorted((r["seed"],r["tick"]) for r in rows)==sorted((r["seed"],r["tick"]) for r in entries)
            totals={m:sum((Counter(r["arms"][m]) for r in rows),Counter()) for m in ("recorded","ground_pass","hosted")}
            reports[group]=dict(n=len(rows),fixtures_with_opportunities=len(paths),totals=totals)
            print(group,json.dumps(reports[group]),flush=True)
    finally:
        for extra in cache.specialists.values():extra.db.close()
        cache.db.close()
    eligible=all(s["totals"]["hosted"]["gf"]>s["totals"]["recorded"]["gf"] and
                 s["totals"]["hosted"]["ga"]<=s["totals"]["recorded"]["ga"] and
                 s["totals"]["hosted"]["target_first"]>s["totals"]["recorded"]["target_first"] for s in reports.values())
    save(OUT/"report.json",dict(groups=reports,eligible=eligible))
    print("Eligible",eligible,flush=True)


if __name__=="__main__":
    main()
