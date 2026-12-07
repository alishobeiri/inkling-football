"""Measure separate marking assignments on actual scoring attacks and independent full medium games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import sys

from audit_attack_origins import origins
from audit_possession_threats import sources
from test_restart_flight import ROOT, SOURCE, SCENARIO, config, fixtures, qualification, twenty_clean_wins
from marking_assignments import GUIDE, assignments, briefing
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats
from player_context import messages_at, system_prompt
from sampling_protocol import MENU_SUFFIX
from test_carry_pressure import improved

OUT = SOURCE.parents[2]/"shared-marking"
SYSTEM = system_prompt(12,SCENARIO,1,GUIDE)+MENU_SUFFIX


def attack_counts(game):
    phases,goals=origins(game)
    rows=game["decisions"]
    totals=Counter(matches=1,goals=goals)
    for phase in phases:
        start=phase["tick"]
        if start>=len(rows):
            continue
        score=rows[start]["state"]["score"]
        prev=None
        looks=0
        seen=False
        in_box=False
        for t in range(start,len(rows)):
            st=rows[t]["state"]
            if st["mode"]!="normal" or st["score"]!=score or st["possession"][0]==0:
                break
            v=assignments(st)
            if looks or v:
                in_box |= st["possession"][0]==1 and st["ball"][0]*54.4 < -37.9 and abs(st["ball"][1]*83.6)<20.16
            if v is None:
                continue
            pair=(v["carrier"],v["runner"])
            if pair==prev:
                continue
            prev=pair
            looks+=1
            for r in rows[t+1:t+31]:
                later=r["state"]
                if later["mode"]!="normal" or later["score"]!=score or later["possession"][0]==0:
                    break
                if later["possession"][0]==1 and later["possession"][1]!=pair[0]:
                    seen |= later["possession"][1]==pair[1]
                    break
        totals["attacks"]+=1
        if looks:
            totals.update(attacks_with_assignment=1,marked_runner_received=int(seen),box_after_assignment=int(in_box),
                          goals_after_assignment=phase["goals"])
    return totals


def audit_path(path):
    return attack_counts(load_match(path))


def settings(mode):
    f=config("meet")
    if mode!="original":
        f["marking_assignments"]=dict(system=SYSTEM,mode=mode)
    return f


def measure(stage,mode,seeds):
    scores=[]
    passes,choices=Counter(),Counter()
    for game in fixtures(OUT/stage/mode,settings(mode),seeds):
        scores.append(game["score"])
        passes.update(passing_stats(game))
        if mode=="original":
            continue
        for i,row in enumerate(game["decisions"]):
            cue=briefing(game,i)
            if cue and messages_at(game,i)[0]["content"]==SYSTEM:
                assert row["reply"] in cue[1]
                choices["offered"]+=1
                choices["marked"]+=row["reply"]==next(k for k in cue[1] if
                    " in their passing lane" in cue[0].split(k+"=")[1].split(" | ")[0] or
                    " on the goal side" in cue[0].split(k+"=")[1].split(" | ")[0])
    return dict(**score_totals(scores),scores=scores,passing=passes,choices=choices)


def main():
    OUT.mkdir(exist_ok=True)
    if "--audit" in sys.argv:
        with ProcessPoolExecutor(max_workers=4) as pool:
            records=list(pool.map(audit_path,sources()))
        totals=sum(records,Counter())
        save(OUT/"attack-audit.json",totals)
        print(totals,flush=True)
        return
    stages={"development":list(range(10773,10793)),"confirmation":list(range(10793,10833))}
    save(OUT/"design.json",dict(seeds=stages,parent="Verified long-free-kick forecast",
        method="Match distinct defenders to the carrier and up to two onside runners by total estimated travel "
        "distance. Offer a covering button to @ only when a different assigned defender is close enough to press. "
        "Compare receiver-side marking to cutting the supply lane, using the same hosted checkpoint.",
        rule="Require no increase in goals against or decrease in clean wins, strict improvement in either, "
        "at most one win lost and at least 85% as many goals scored at each stage. Advance the better eligible variant."))
    modes=("original","mark","lane")
    for stage,seeds in stages.items():
        with ThreadPoolExecutor(max_workers=len(modes)) as pool:
            jobs={k:pool.submit(measure,stage,k,seeds) for k in modes}
            result={k:j.result() for k,j in jobs.items()}
        save(OUT/f"{stage}.json",result)
        print(stage,{k:[r[n] for n in ("wins","clean_wins","goals_for","goals_against","choices")] for k,r in result.items()},flush=True)
        eligible=[k for k in modes[1:] if result[k]["choices"]["marked"] and improved(result[k],result["original"])]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage))
            return
        pick=max(eligible,key=lambda k:(result[k]["clean_wins"],-result[k]["goals_against"],result[k]["goals_for"]))
        modes=("original",pick)
    path,r=qualification(OUT/"confirmation"/pick,"medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(path,"hard")


if __name__=="__main__":
    main()
