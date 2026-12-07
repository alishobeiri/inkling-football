"""Isolate passing to a genuinely clear outlet and whether a punt helps when no such pass is on."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

from audit_new_qualifications import audit
from branch_runner_or_carrier import PARENT
from match_store import save
from replay_risky_regains import OUT as PROJECT,tally
from test_regain_distribution import evaluate as run_matches,read
from test_restart_flight import qualification,twenty_clean_wins

OUT=PROJECT/"visible-outlet"
STAGES=dict(development=list(range(13423,13435)),confirmation=list(range(13435,13475)))


def profiles(stage):
    read(PROJECT/(stage+".json"))
    read(PROJECT/"shot-clearance"/(stage+".json"))
    goals={}
    for p in sorted((PROJECT/stage).glob("seed-*.json")):
        rs=json.loads(p.read_text())["records"]
        extra=json.loads((PROJECT/"shot-clearance"/stage/p.name).read_text())["records"]
        assert [(r["seed"],r["tick"],r["facts"]) for r in rs]==[(r["seed"],r["tick"],r["facts"]) for r in extra]
        for a,b in zip(rs,extra):
            a["outcomes"].update(b["outcomes"])
            goals[a["seed"],a["tick"]]=a
    counts={k:Counter() for k in ("usual","open_pass","open_pass_else_boot")}
    for v in goals.values():
        for m,c in counts.items():
            key=("usual" if m=="usual" else "pass" if v["facts"]["clear"] else "boot" if m=="open_pass_else_boot" else "usual")
            c.update(tally([v],key))
    return counts


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(stages=STAGES,rule=(
        "The first 40 games suggested a difference between clear and contested lanes. Freeze two refinements "
        "before reading held-out position outcomes. Both use the immediate short pass only when the estimated "
        "direction selects an outfielder with an open lane and room. Otherwise keep ordinary play or tap Shoot "
        "for distance. To advance require fewer goals against, at least 90% of goals for, and more next touches "
        "by teammates in both sets. Preserve that ordering when selecting for full games. Compare on 12 "
        "fresh medium matches, then 40, with authentic model choices and the clean-win gate intact.")))
    modes=["open_pass","open_pass_else_boot"]
    for stage in STAGES:
        r=profiles(stage)
        b=r["usual"]
        modes=[m for m in modes if r[m]["ga"]<b["ga"] and r[m]["gf"]>=.9*b["gf"] and r[m]["teammate"]>b["teammate"]]
        if stage=="development":
            modes.sort(key=lambda m:(r[m]["ga"],-r[m]["gf"],-r[m]["teammate"]))
        save(OUT/(stage+"-replays.json"),dict(results=r,eligible=modes))
        print(stage,r,modes,flush=True)
        if not modes:
            break
    if not modes:
        save(OUT/"decision.json",dict(stopped="replays",stage=stage))
    else:
        mode=modes[0]
        for stage,seeds in STAGES.items():
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs={m:pool.submit(run_matches,stage,m,seeds,OUT) for m in ("usual",mode)}
                r={m:j.result() for m,j in jobs.items()}
            a,b=r[mode],r["usual"]
            save(OUT/(stage+".json"),r)
            print("matches",stage,r,flush=True)
            if not(a["choices"].get("chosen_p",0)>0 and a["wins"]>=b["wins"] and a["clean_wins"]>=b["clean_wins"]
                   and a["goals_against"]<=b["goals_against"] and a["goals_for"]>=.9*b["goals_for"]
                   and (a["clean_wins"]>b["clean_wins"] or a["goals_against"]<b["goals_against"])):
                save(OUT/"decision.json",dict(stopped=stage,mode=mode))
                break
        else:
            folder,r=qualification(OUT/"confirmation"/mode,"medium")
            audit(folder,PARENT,"paired-switch-only")
            save(OUT/"decision.json",dict(qualification=str(folder),selected=mode))
            if r["passed"] and twenty_clean_wins(r["scores"]):
                qualification(folder,"hard")
