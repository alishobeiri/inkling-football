"""Ask the coaches to interpret paired race outcomes and validate Inkling's choices on reserved passes."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from branch_running_ball import OUT as REPLAYS,PROJECT
from evaluate_inkling import DecisionCache
from match_analysis import score_totals
from match_store import load_match,save
from player_context import system_prompt
from race_decision import GUIDE,opening
from sampling_protocol import MENU_SUFFIX
from test_restart_flight import ROOT,SCENARIO,CACHE,fixtures
from test_running_ball import compare
from test_transition_handoff import SOURCE,settings

OUT=REPLAYS/"coached-routes"
MODEL=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
LOCAL=dict(neutral="",guarded="Keep the usual route when you will arrive late or when nobody else covers "
           "the inside. Consider meeting the ball if you are early and another defender provides cover. "
           "Check the direction before choosing.")


def config(advice):
    cfg=settings("original")
    if advice is not None:
        forecast=json.loads((PROJECT/"development/meet/features.json").read_text())["running_ball"]
        cfg["race_decision"]=dict(forecast=forecast,
            system=system_prompt(12,SCENARIO,1,GUIDE+("\n"+advice if advice else ""))+MENU_SUFFIX)
    return cfg


def coaches():
    from dotenv import load_dotenv
    from football_loop import coach
    load_dotenv(ROOT/".env")
    report=json.loads((REPLAYS/"train.json").read_text())
    rank=json.loads((REPLAYS/"rank-agreement-training.json").read_text())
    context=("The only situation you are coaching is a fast, low opposing pass. Inkling gets two or three legal "
             "direction buttons, our usual route, stepping into the projected touch, or covering from inside. "
             "The forecast shows a race (early / tied / late), position relative to the next touch, whether a "
             "teammate provides cover, and whether the usual ranking was strong. Draft at most 70 words for "
             "this exact decision. Goals for/against in these 16-second windows are observed after replaying "
             "the same ball, with the same player continuing after the flight. In the second table gf/ga/box "
             "are changes relative to our usual play. Avoid exaggerated claims from small groups. "+
             json.dumps(dict(replay=report,rank=rank),separators=(",",":")))
    (OUT/"coach-request.txt").write_text(context+"\n")
    source=PROJECT.parent/"switch-of-play/development/inside"
    matches=[load_match(p) for p in sorted(source.glob("match-*.json"))[:3]]
    if not (OUT/"fable.txt").is_file():
        result=coach(matches,OUT,context)
        (OUT/"fable.txt").write_text(result.strip()+"\n")


def entries(folder):
    records=[];skipped=0
    cfg=config("")
    for path in sorted(folder.glob("match-*.json")):
        g=load_match(path);g["features"]=cfg
        data=json.loads((REPLAYS/"test"/path.name.replace("match-","seed-")).read_text())
        for case in data["records"]:
            menu=opening(g,case["at"])
            assert menu and menu[2]
            # Keep the same openings for every prompt. Each menu button must have an exact
            # native branch whose first actual key and subsequent route match the live player.
            if not all(m in case["outcomes"] and case["outcomes"][m]["first"]==k for k,m in menu[2].items()):
                skipped+=1
                continue
            records.append(dict(seed=g["seed"],tick=case["at"],text=menu[1],keys=menu[2],outcomes=case["outcomes"]))
    return records,skipped


def assess(rows,advice):
    cache=DecisionCache(CACHE,"",MODEL)
    system=config(advice)["race_decision"]["system"]
    obs=sorted({r["text"] for r in rows})
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            answers=dict(zip(obs,pool.map(lambda o:cache.choose(o,system),obs)))
    finally:cache.db.close()
    c=Counter()
    for r in rows:
        key=answers[r["text"]];m=r["keys"][key];o=r["outcomes"][m];b=r["outcomes"]["original"]
        c.update(cases=1,goals_for=o["gf"],goals_against=o["ga"],parent_for=b["gf"],parent_against=b["ga"],
                 our_first_touch=o["control"]=="ours",box=o["box"],parent_box=b["box"])
        c[m]+=1
    return c


def acceptable(r):
    return (r.get("meet",0)+r.get("screen",0)>=5 and r["goals_against"]<=r["parent_against"]
            and r["goals_for"]>=r["parent_for"] and (r["goals_against"]<r["parent_against"] or r["goals_for"]>r["parent_for"]))


def full(stage,m,seeds):
    advice=None if m=="original" else LOCAL[m] if m in LOCAL else (OUT/(m+".txt")).read_text().strip()
    scores=[];c=Counter()
    for g in fixtures(OUT/stage/m,config(advice),seeds):
        scores.append(g["score"])
        if advice is not None:
            for i,r in enumerate(g["decisions"]):
                cue=opening(g,i)
                if cue and cue[2]:
                    route=cue[2][r["reply"]];c.update(choices=1,steered=route!="original");c[route]+=1
    return dict(**score_totals(scores),scores=scores,balls=c)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    if sys.argv[1:]==["--coaches"]:
        coaches();return
    local="--local" in sys.argv
    if not local and not (OUT/"fable.txt").exists():
        subprocess.run([str(ROOT/".football/bin/python"),__file__,"--coaches"],cwd=ROOT,check=True)
    if sys.argv[1:]==["--prepare"]:return
    advice=LOCAL if local else dict(neutral="",astra=(OUT/"astra.txt").read_text().strip(),fable=(OUT/"fable.txt").read_text().strip())
    folders=[PROJECT.parent/"turnover-first-steps/held-sprint-handoff/target-distance/development/original",
             PROJECT/"confirmation/original"]
    save(OUT/"evaluation-plan.json",dict(select=str(folders[0]),check=str(folders[1]),
        rule="Select on twenty whole reserved fixtures and check once on forty others, using identical eligible "
             "native snapshots for all prompts. Require real deviations, no more concessions, at least the goals "
             "scored by the parent and a strict improvement on at least one score metric at each stage. "
             "Then compare complete matches on new fixture groups."))
    names=list(advice)
    for stage,folder in zip(("selection","validation"),folders):
        rows,skip=entries(folder)
        reports={k:assess(rows,advice[k]) for k in names}
        save(OUT/(stage+".json"),dict(eligible=len(rows),unmatched=skip,results=reports))
        print(stage,len(rows),skip,reports,flush=True)
        eligible=[k for k,r in reports.items() if acceptable(r)]
        if not eligible:
            save(OUT/"decision.json",dict(stopped=stage));return
        names=[max(eligible,key=lambda k:(-reports[k]["goals_against"],reports[k]["goals_for"],-reports[k]["box"]))]
    compare(OUT,dict(development=list(range(11433,11453)),confirmation=list(range(11453,11493))),
            ("original",names[0]),full,"Confirm the coach's decision at pass release in full medium matches.")


if __name__=="__main__":
    main()
