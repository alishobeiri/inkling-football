"""Show recent motion and measured possession and goal outcomes from similar defensive releases."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from compare_releasing_the_defenders_heading import OUT as BANK, grade
from evaluate_inkling import DecisionCache
from hard_evals import CACHE, check, read, signature
from match_store import save
from replay_box_entry_choices import PARENT
from sampling_protocol import MENU_SUFFIX


OUT=BANK/"hosted-menus"
SYSTEM=("You control @, defending the left goal. Decide whether to keep the current sprinting direction "
        "or release the direction. Watch whether you are closing the gap or overrunning the shooting lane. "
        "One button for this tick."+MENU_SUFFIX)


def events(group):
    return [dict(e,seed=data["seed"]) for p in sorted((BANK/group).glob("match-*.json"))
            for data in [read(p)] for e in data["events"]]


def separation(a,b):
    # A metre of gap change over half a second matters more than a metre of absolute distance.
    return ((a["gap"]-b["gap"])**2/16 + (a["closing"]-b["closing"])**2 +
            (a["projected_goalward"]-b["projected_goalward"])**2 +
            (a["seconds"]-b["seconds"])**2*4 + int(a["cover"]!=b["cover"]))


def with_outcomes(e,examples):
    counts=Counter()
    used=set()
    for row in sorted(examples,key=lambda r:separation(e["visible"],r["visible"])):
        if row["seed"] in used:
            continue
        used.add(row["seed"])
        for k,v in row["arms"].items():
            counts[k+"goals"]+=v["120"]["conceded"]
            counts[k+"regains"]+=v["50"]["regain"] is not None
        if len(used)==20:
            break
    check(len(used)==20,"Too few distinct training matches")
    text,options=e["visible"]["text"].split("5=",1)
    return (text+"In 20 similar replay positions from different games, with later buttons fixed, "
            +f"keeping direction conceded within 12 s {counts['5goals']}/20 and recovered within 5 s {counts['5regains']}/20. "
            +f"Releasing direction conceded {counts['xgoals']}/20 and recovered {counts['xregains']}/20. "
            +"5="+options)


def qualifies(grades,mode):
    a,b=grades["usual"],grades[mode]
    return (b["changed"]>=3 and b["120_ga"]<=a["120_ga"] and b["50_ga"]<=a["50_ga"]
            and b["120_gf"]>=a["120_gf"] and b["120_regains"]>=a["120_regains"])


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),bank=signature(BANK/"design.json"),
        method="Hear from the hosted player on the same two buttons, with recent gap changes and projected distance. "
        "Compare including versus omitting actual paired outcomes in 20 nearest positions, one per training match. "
        "Select once using 20 tuning matches, prioritize fewer 12-second concessions, then five-second concessions "
        "and 12-second regains. Require no worse 5s or 12s goals against, 12s attack or 12s regains and at least "
        "three changed decisions on each group. Require fewer total 12s goals against on 40 and 60 distinct "
        "development matches before playing full games."))
    def wait(group):
        while not (BANK/(group+"-native.json")).exists():
            sleep(5)
    wait("train")
    training=events("train")
    cache=DecisionCache(CACHE,SYSTEM,(PARENT/"players/current/sampler-checkpoint.txt").read_text().strip())
    winner=None
    saved=0
    passed=True
    try:
        for group in ("tune","public","archived"):
            wait(group)
            cases=events(group)
            check(not {r["seed"] for r in training}.intersection(r["seed"] for r in cases),"Training collision")
            def ask(e):
                modes=[winner] if winner else ["geometry","similar_games"]
                choices={"usual":"x"}
                for mode in modes:
                    text=e["visible"]["text"] if mode=="geometry" else with_outcomes(e,training)
                    key=cache.choose(text)
                    check(key in ("5","x"),"Unlisted direction choice")
                    choices[mode]=key
                return dict(e,choices=choices)
            with ThreadPoolExecutor(4) as pool:
                decisions=list(pool.map(ask,cases))
            totals={mode:grade(decisions,lambda e,m=mode:e["choices"][m]) for mode in decisions[0]["choices"]}
            save(OUT/(group+"-result.json"),totals)
            save(OUT/(group+"-picks.json"),[dict(seed=e["seed"],tick=e["tick"],choices=e["choices"]) for e in decisions])
            print(group,totals,flush=True)
            if group=="tune":
                candidates=[m for m in ("geometry","similar_games") if qualifies(totals,m)]
                if not candidates:
                    save(OUT/"decision.json",dict(advance=False,stopped_at="tune"))
                    return
                winner=min(candidates,key=lambda m:(totals[m]["120_ga"],totals[m]["50_ga"],-totals[m]["120_regains"]))
            else:
                passed &= qualifies(totals,winner)
                saved+=totals["usual"]["120_ga"]-totals[winner]["120_ga"]
        save(OUT/"decision.json",dict(advance=passed and saved>0,selected=winner,development_concessions_saved=saved))
    finally:
        cache.db.close()


if __name__=="__main__":
    main()
