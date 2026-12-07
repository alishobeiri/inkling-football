"""Score Inkling's choice between two runners using paired outcomes from the same native positions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from dotenv import load_dotenv

from branch_guard_receiver import CACHE, COMPETING, PARENT, PLAYERS, ROOT, groups
from defensive_switch import SWITCH_RULES
from evaluate_inkling import DecisionCache
from guard_receiver import GUIDE, other_cover, ranked_targets
from match_store import load_match, save
from phase_controls import keys_for, options
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import SCENARIO

OUT=PLAYERS/"cover-coaching"


def examine(stage,paths):
    cases=[]
    for p in paths:
        records=json.loads((COMPETING/("competing-"+stage)/p.name.replace("match-","seed-")).read_text())["records"]
        if not records:
            continue
        game=load_match(p)
        controls=keys_for(*options(game["features"]))
        for case in records:
            s=game["decisions"][case["tick"]]["state"]
            result=case["outcomes"]
            usual=result["usual"]["first"]
            labels={usual:controls[usual].replace("_"," ")+" as usual"}
            branches={usual:"usual"}
            tags={v["runner"]:v for v in ranked_targets(s,range(1,11))}
            for rank in ("first","second"):
                v=result[rank]
                key,shirt=v["first"],v["target"]
                if key==usual and v["changed"]:
                    # One first button would correspond to two different follow-up plans.
                    break
                f=tags[shirt]
                lane="open" if f["lane"]>=2.5 else "narrow"
                gap="nearby" if f["gap"]<=6.5 else "several metres away"
                desc=f"mark their #{shirt} ({gap}, {lane} lane, {other_cover(s,f)})"
                labels[key]=labels[key]+" and "+desc if key in labels else desc
                branches[key]=rank
            else:
                order=sorted(labels,reverse=bool(case["tick"]%2))
                text="A teammate is nearer the passer. "+" | ".join(f"{k}={labels[k]}" for k in order)
                cases.append(dict(seed=game["seed"],tick=case["tick"],prompt=text,branches=branches,outcomes=result))
    return cases


if __name__=="__main__":
    load_dotenv(ROOT/".env")
    systems={}
    for name in ("uncoached","astra","fable"):
        advice=GUIDE
        if name!="uncoached":
            raw=(OUT/(name+".txt")).read_text()
            advice+=" "+raw[raw.index("Defending,"):].strip()
        systems[name]=system_prompt(12,SCENARIO,1,advice)+"\n"+SWITCH_RULES+MENU_SUFFIX
    save(OUT/"replay-design.json",dict(systems=systems,method="Ask Inkling to choose its usual movement or mark one "
        "of two reachable runners. The offered buttons map to measured plans of up to one second. Exclude cases "
        "where the same button could start two different plans. Evaluate goals over the 12-second replay and "
        "regains before the first new phase. Retain a coach only if it preserves both goal totals against usual "
        "and uncoached play and improves one of goals or regains in both cohorts."))
    sets=groups()
    cache=DecisionCache(CACHE,"",(PARENT/"sampler-checkpoint.txt").read_text().strip())
    eligible=["astra","fable"]
    try:
        for stage,files in (("development",sets["train"]),("reserved",sets["test"])):
            cases=examine(stage,files)
            jobs=sorted({(name,c["prompt"]) for c in cases for name in systems})
            def decide(job):
                name,prompt=job
                return cache.choose(prompt,systems[name])
            with ThreadPoolExecutor(max_workers=8) as pool:
                answers=dict(zip(jobs,pool.map(decide,jobs),strict=True))
            result={}
            for name in ("usual",*systems):
                counts=Counter()
                for c in cases:
                    mode="usual" if name=="usual" else c["branches"][answers[name,c["prompt"]]]
                    v=c["outcomes"][mode]
                    counts.update(cases=1,changed=v["changed"],**{k:v[k] for k in ("gf","ga","regained","box")})
                result[name]=counts
            eligible=[m for m in eligible if result[m]["changed"]>0 and all(result[m]["ga"]<=c["ga"]
                and result[m]["gf"]>=c["gf"] and (result[m]["ga"]<c["ga"] or result[m]["gf"]>c["gf"] or result[m]["regained"]>c["regained"])
                for c in (result["usual"],result["uncoached"]))]
            save(OUT/(stage+"-replays.json"),dict(results=result,eligible=eligible))
            print(stage,result,eligible,flush=True)
        save(OUT/"replay-decision.json",dict(eligible=eligible))
    finally:
        cache.db.close()
