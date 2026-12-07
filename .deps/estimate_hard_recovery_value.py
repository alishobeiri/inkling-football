"""Learn from paired action returns and measure the hosted decision with that evidence."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_pre_receipt_motion import groups
from coach_defensive_examples import OUT as COACH,wait_for
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from learn_hard_defensive_examples import OUT as STUDY
from match_store import load_match,save
from play_crowded_warning import read
from recovery_action_values import SYSTEM,context,features
from recovery_examples import offer

OUT=STUDY/"paired-action-values"
KEYS=("gf","ga","won_within_3s","box")


def situations(stage,cfg):
    wait_for(COACH/(stage+"-outcomes.json"))
    outcomes={(r["seed"],r["tick"]):r for r in read(COACH/(stage+"-outcomes.json"))}
    events=[]
    for p in groups()[stage]:
        saved=read(STUDY/stage/p.name.replace("match-","seed-"))["records"]
        if not saved:continue
        rs=load_match(p)["decisions"]
        for entry in saved:
            r=outcomes.pop((entry["seed"],entry["tick"]))
            i=entry["tick"]
            text,tag=offer(rs,i,r["current"],cfg)
            assert text==r["text"] and tag==entry["tag"]
            events.append((r,rs[i]["state"],tag))
    assert not outcomes
    return events


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(
        method="Use only the screen cohort to build a contextual estimate for the current button and proposed example direction. Both buttons have verified twenty-second returns at every opening. For each query retrieve the sixteen closest examples from different matches by relative movement, proposed change in separation and goal-side position. Give Inkling both measured score counts, three-second recoveries and central entries. Use leave-one-game-out retrieval when reporting training performance. Test the frozen library and prompt on the second forty distinct matches. Later ticks use the original recovery context. Require no more conceded and no lower goal difference than both the incumbent and original factual policy in the held-out cohort, with at least five changes from the original context and a strict improvement over incumbent goals against or box entries."))
    cfg=read(STUDY/"model.json");train=situations("screen",cfg)
    library=[]
    for r,s,tag in train:
        res={k:[r["returns"][r[k]][m] for m in KEYS] for k in ("current","alternative")}
        library.append(dict(seed=r["seed"],x=features(s,tag),returns=res))
    model=dict(library=json.dumps(library,separators=(",",":")))
    frozen_json(OUT/"model.json",model)
    p=groups()["screen"][0].parent
    cache=DecisionCache(CACHE,"",(p/"sampler-checkpoint.txt").read_text().strip())
    try:
        reports={}
        for stage in ("screen","second"):
            cases=train if stage=="screen" else situations(stage,cfg)
            def sample(item):
                r,s,tag=item
                prompt,stats=context(s,tag,r["text"],model,r["seed"] if stage=="screen" else None)
                choice=cache.choose(prompt,SYSTEM)
                assert choice in tag["options"]
                return dict(seed=r["seed"],tick=r["tick"],key=choice,text=prompt,nearest_totals=stats)
            with ThreadPoolExecutor(4) as pool:sampled=list(pool.map(sample,cases))
            metrics={k:Counter() for k in ("current","factual","learned_context")}
            changes=0
            for (r,_,_),d in zip(cases,sampled,strict=True):
                changes+=r["first"]!=d["key"]
                for name,key in (("current",r["current"]),("factual",r["first"]),("learned_context",d["key"])):
                    metrics[name].update(r["returns"][key])
            a,b,c=metrics.values()
            passed=bool(changes>=5 and c["ga"]<=min(a["ga"],b["ga"]) and c["gf"]-c["ga"]>=max(
                a["gf"]-a["ga"],b["gf"]-b["ga"]) and (c["ga"]<a["ga"] or c["box"]<a["box"]))
            reports[stage]=dict(n=len(cases),changed=changes,metrics=metrics,passed=passed)
            save(OUT/(stage+"-choices.json"),sampled)
            save(OUT/(stage+"-results.json"),reports[stage]);print(stage,reports[stage],flush=True)
        save(OUT/"decision.json",dict(groups=reports,advance=reports["second"]["passed"]))
    finally:cache.db.close()


if __name__=="__main__":main()
