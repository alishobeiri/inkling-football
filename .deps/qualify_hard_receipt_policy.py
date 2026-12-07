"""Select one frozen challenger on sixty shared fixtures and qualify it on forty untouched fixtures."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, play
from match_analysis import score_totals
from match_store import save
from measure_hard_first_touch import summarize
from measure_reactive_outlet_matches import measure
from qualify_inkling import file_hash
from replicate_receipt_outlet import OUT as REPEAT, SEEDS
from test_receipt_outlet_matches import STUDY, player


OUT=STUDY/"qualification"
GROUPS={"first":list(range(18945,18965)),"second":list(range(18965,18985))}


def read(path):
    return json.loads(path.read_text())


def select():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"protocol.json", dict(
        candidates=["geometry","rl","learned"],qualifying_seeds=GROUPS,
        selection="Compare only frozen candidates run on all sixty shared fixtures. Among candidates with no "
                  "more goals conceded, at least as many clean wins and wins and at least 95% of original goals, "
                  "pick greatest goal margin, then most clean wins, then fewest goals conceded. Record the original "
                  "forty-game and twenty-game findings separately. These sixty games select one challenger.",
        qualification="Freeze that single candidate before playing any of the next forty deliberately untouched "
                      "hard fixtures. Promote only with fewer goals conceded, more clean wins, no fewer goals scored "
                      "and no fewer wins on these forty combined, with no increase in second-cohort concessions. Evaluate "
                      "all forty once. Report both twenty-game groups and paired match-level uncertainty."
    ))
    totals={}
    for m in ("usual","geometry","rl","learned"):
        p=REPEAT/"fresh"/m
        v=read(p/"verified-decisions.json")
        assert {r["seed"] for r in v}==set(SEEDS) and all(r["verified_decisions"]==3001 for r in v)
        scores=read(p/"summary.json")["scores"]
        first=read(STUDY/(("geometry" if m=="usual" else m)+"-results.json"))["matches"]
        assert [r["seed"] for r in first]==list(range(18845,18885))
        totals[m]=score_totals([r["scores"]["usual" if m=="usual" else "touch"] for r in first]+scores)
    old=totals["usual"]
    eligible={m:(s["goals_for"]-s["goals_against"],s["clean_wins"],-s["goals_against"])
              for m,s in totals.items() if m!="usual" and s["goals_against"]<=old["goals_against"]
              and s["clean_wins"]>=old["clean_wins"] and s["goals_for"]>=.95*old["goals_for"] and s["wins"]>=old["wins"]}
    if not eligible:raise RuntimeError("No qualifying challenger in the sixty-match pool")
    selected=max(eligible,key=eligible.get);frozen=player(selected)
    frozen_json(OUT/"challenger.json",dict(mode=selected,sixty=totals,player=str(frozen),
                features_sha256=file_hash(frozen/"features.json"),tactics_sha256=file_hash(frozen/"tactics.txt")))
    print("Challenger",selected,totals,flush=True)


def evaluate(group):
    choice=read(OUT/"challenger.json")
    def fixture(m):
        source=player(m);dest=OUT/group/m
        if m!="usual":assert file_hash(source/"features.json")==choice["features_sha256"]
        play(dest,"hard","usual",GROUPS[group],"frozen",None,None,None,source)
        subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fixture,("usual",choice["mode"])))


def finish():
    choice=read(OUT/"challenger.json");m=choice["mode"]
    measure(m,OUT,GROUPS)
    data=read(OUT/(m+"-results.json"));total=data["summary"]
    a,b=total["stats"]["usual"],total["stats"]["touch"]
    passed=data["passed"] and b["goals_for"]>=a["goals_for"]
    fresh=REPEAT/(m+"-results.json")
    if not fresh.exists():measure(m,REPEAT,{"fresh":SEEDS})
    hundred=summarize(read(STUDY/(m+"-results.json"))["matches"]+read(fresh)["matches"]+data["matches"])
    root=STUDY.parent.parent;current=read(root/"selection.json")
    previous=root/"selection.json"
    selected=player(m) if passed else player("usual")
    report=dict(qualified=passed,challenger=m,retained=str(selected.relative_to(root)),selection=choice["sixty"],
                final_forty=total,groups=data["groups"],all_hundred=hundred,
                feature_sha256=file_hash(selected/"features.json"))
    save(OUT/"result.json",report)
    if passed:
        prior=STUDY/"previous-selection.json"
        if not prior.exists():
            assert (root/current["player"]).resolve()==player("usual").resolve()
            frozen_json(prior,current)
        parent=read(prior)
        assert current["player"] in (parent["player"],report["retained"])
        updated=dict(parent,player=report["retained"],feature_sha256=report["feature_sha256"],
            selected="First-touch pass or carry ("+m+"); trailing defensive specialist",
            previous_selection=str(prior.relative_to(root)),paired_report=str((OUT/"result.json").relative_to(root)),
            reason="After sixty development fixtures, one frozen policy cleared a separate forty-match hard qualification.",
            next_target="Increase the clean-win rate further. Audit own-half pass requests that fail to reach ball contact.")
        if m=="rl":
            weights=next((STUDY/"adapter/local-weights").rglob("adapter_model.safetensors"))
            updated.update(outlet_weights=str(weights.relative_to(root)),outlet_weights_sha256=file_hash(weights))
        save(previous,updated)
    print(m,"qualified",passed,total["stats"],total["paired"],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="select":select()
    elif sys.argv[1]=="finish":finish()
    else:evaluate(sys.argv[1])
