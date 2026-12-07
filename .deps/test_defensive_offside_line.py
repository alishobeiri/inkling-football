"""Check how often @ keeps an attacker onside and test a selective step toward the defensive line."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from audit_attack_origins import origins
from audit_possession_threats import sources
from test_restart_flight import SOURCE, SCENARIO, fixtures, config, qualification, twenty_clean_wins
from defensive_offside_line import GUIDE, read, briefing
from match_analysis import score_totals
from match_store import load_match, save
from player_context import system_prompt
from sampling_protocol import MENU_SUFFIX
from test_carry_pressure import improved

OUT=SOURCE.parents[2]/"defensive-offside-line"
SYSTEM=system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX


def audit(path):
    g=load_match(path)
    phases,goals=origins(g)
    rows=g["decisions"]
    results=Counter(games=1,conceded=goals)
    for p in phases:
        start=p["tick"]
        if start>=len(rows):
            continue
        score=rows[start]["state"]["score"]
        exposed=False
        eligible=False
        received=False
        for t in range(start,len(rows)):
            s=rows[t]["state"]
            if s["mode"]!="normal" or s["score"]!=score or s["possession"][0]==0:
                break
            a=read(s)
            if a:
                exposed=True
                if a["deep"]!=s["active"] or a["helper"]>8 or a["carrier_gap"]<6:
                    continue
                eligible=True
                if not received:
                    for rr in rows[t+1:t+26]:
                        later=rr["state"]
                        if later["mode"]!="normal" or later["score"]!=score or later["possession"][0]==0:
                            break
                        if later["possession"][0]==1 and later["possession"][1]!=a["carrier"]:
                            received=later["possession"][1]==a["runner"]
                            break
        results.update(possessions=1,exposed=exposed,controlled_and_supported=eligible,target_received=received,
                       scored_with_exposure=exposed*p["goals"],scored_with_eligible=eligible*p["goals"])
    return results


def measure(stage,mode,seeds):
    fs=config("meet")
    if mode!="original":
        fs["defensive_offside_line"]=dict(mode=mode,system=SYSTEM)
    scores=[]
    choices=Counter()
    for g in fixtures(OUT/stage/mode,fs,seeds):
        scores.append(g["score"])
        if mode!="original":
            for t,row in enumerate(g["decisions"]):
                if cue:=briefing(g,t):
                    assert row["reply"] in cue[1]
                    choices.update(offers=1,stepped=row["reply"]=="6")
    return dict(**score_totals(scores),scores=scores,choices=choices)


def main():
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        a=sum(pool.map(audit,sources()),Counter())
    save(OUT/"audit.json",a)
    print("line exposure",a,flush=True)
    if a["scored_with_eligible"]<3:
        save(OUT/"decision.json",dict(stopped="few actionable scoring attacks"))
        return
    studies={"development":list(range(11013,11033)),"confirmation":list(range(11033,11073))}
    save(OUT/"design.json",dict(seeds=studies,method="The controlled outfielder is second-deepest behind the keeper "
         "and is the only player keeping their runner onside. A teammate is close to the opponent with the ball. "
         "Compare offering a step up generally or only within 3.5 m of the runner's depth with support within 5 m. "
         "Repeat the clean-win and concession gate on independent games before qualification."))
    arms=("original","near","supported")
    for stage,seeds in studies.items():
        with ThreadPoolExecutor(max_workers=len(arms)) as pool:
            jobs={k:pool.submit(measure,stage,k,seeds) for k in arms}
            r={k:v.result() for k,v in jobs.items()}
        save(OUT/f"{stage}.json",r)
        print(stage,{k:[a[n] for n in ("wins","clean_wins","goals_for","goals_against","choices")] for k,a in r.items()},flush=True)
        keep=[k for k in arms[1:] if r[k]["choices"]["stepped"] and improved(r[k],r["original"])]
        if not keep:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        best=max(keep,key=lambda k:(r[k]["clean_wins"],-r[k]["goals_against"],r[k]["goals_for"]))
        arms=("original",best)
    p,r=qualification(OUT/"confirmation"/best,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(p,"hard")


if __name__=="__main__":
    main()
