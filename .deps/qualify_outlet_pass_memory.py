"""Qualify a grounded passing intention on untouched hard games after verifying actual recipients."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys
import time

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from match_analysis import score_totals
from match_store import load_match,save
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare
from test_receipt_outlet_matches import STUDY,player
from test_two_touch_receivers import OUT as PARENT


OUT=PARENT/"qualification"
GROUPS={"first":list(range(18985,19005)),"second":list(range(19005,19025))}


def read(path):return json.loads(path.read_text())


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(seeds=GROUPS,method="Outfielder in our half can turn toward an onside teammate "
        "when the current passing lane has at most 1.5 m clearance. Reassess the new route on the next tick. If a pass "
        "is chosen, keep the recipient in context for seven additional ticks or until contact/control changes or the "
        "player abandons the intention. Every optional button is sampled by Inkling. Before using full games, require "
        "at least four more physical deliveries to the named receiver than the identical two-stage prompt without "
        "memory, no fewer actual completed ground passes, and no more goals against or worse goal margin than the "
        "incumbent in the 63 reactive forks. Own-half losses are reported separately. If eligible, compare on forty "
        "unused hard seeds. To promote require strictly fewer goals conceded, more clean wins, no fewer wins or goals "
        "scored overall and no extra concessions in the second group. Report both groups and paired uncertainty."))
    base=player("usual");dest=OUT/"player";dest.mkdir(exist_ok=True)
    fs=read(base/"features.json");fs["outlet_pass_intent"]={"remember_heading":True}
    frozen_json(dest/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/name).exists():shutil.copyfile(base/name,dest/name)
        assert (dest/name).read_bytes()==(base/name).read_bytes()
    return dest


def eligible():
    deadline=time.monotonic()+900
    while not (PARENT/"remembered-contacts.json").exists():
        if time.monotonic()>deadline:raise TimeoutError("Native recipient metrics pending")
        time.sleep(3)
    contacts=read(PARENT/"remembered-contacts.json")["stats"]
    goals=read(PARENT/"remembered-results.json")["stats"]
    a,b=contacts["without_memory"],contacts["with_memory"];old,new=goals["usual"],goals["with_memory"]
    passed=(b["received"]>=a["received"]+4 and b["teammate"]>=a["teammate"] and new["ga"]<=old["ga"]
            and new["gf"]-new["ga"]>=old["gf"]-old["ga"])
    frozen_json(OUT/"branch-screen.json",dict(passed=passed,contacts=contacts,rollouts=goals))
    return passed


def evaluate(group):
    source=freeze()
    if not eligible():return
    def run(m):
        dest=OUT/group/m
        play(dest,"hard","usual",GROUPS[group],"frozen",None,None,None,source if m=="memory" else player("usual"))
        subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,("usual","memory")))


def finish():
    scores={"usual":[],"trained":[]};groups={};usage=Counter();matches=[]
    for group,seeds in GROUPS.items():
        series={"usual":[],"trained":[]}
        for m in ("usual","memory"):
            verified=read(OUT/group/m/"verified-decisions.json")
            assert {v["seed"] for v in verified}==set(seeds) and all(v["verified_decisions"]==3001 for v in verified)
        for seed in seeds:
            games=[load_match(OUT/group/m/f"match-{seed}.json") for m in ("usual","memory")]
            first=None
            for a,b in zip(*(g["decisions"] for g in games),strict=True):
                if first is None:
                    assert a["state"]==b["state"]
                    if a["reply"]!=b["reply"]:
                        tag=b["outlet_intent"];assert tag["stage"]=="turn" and a["reply"]==tag["original"]
                        first=a["frame"]
                if tag:=b.get("outlet_intent"):
                    usage[tag["stage"]+"_offered"]+=1
                    usage[tag["stage"]+"_chosen"]+=b["reply"]==tag["move"]
            if first is None:assert games[0]["final_state"]==games[1]["final_state"]
            for m,g in zip(series,games):
                series[m].append(g["score"]);scores[m].append(g["score"])
            matches.append(dict(seed=seed,usual=games[0]["score"],memory=games[1]["score"],first_changed=first))
        groups[group]=dict(stats={m:score_totals(s) for m,s in series.items()},paired=compare(series,"usual"))
    stats={m:score_totals(s) for m,s in scores.items()};a,b=stats["usual"],stats["trained"]
    second=groups["second"]["stats"]
    passed=(b["goals_against"]<a["goals_against"] and b["clean_wins"]>a["clean_wins"] and
            b["goals_for"]>=a["goals_for"] and b["wins"]>=a["wins"] and
            second["trained"]["goals_against"]<=second["usual"]["goals_against"])
    save(OUT/"results.json",dict(passed=passed,stats=stats,paired=compare(scores,"usual"),groups=groups,menus=usage,matches=matches))
    if passed:
        root=STUDY.parent.parent;current=read(root/"selection.json")
        if (root/current["player"]).resolve()!=OUT/"player":
            assert (root/current["player"]).resolve()==player("usual").resolve()
            frozen_json(OUT/"previous-selection.json",current)
        save(root/"selection.json",dict(current,player=str((OUT/"player").relative_to(root)),
             feature_sha256=file_hash(OUT/"player/features.json"),selected="Remembered receiver and pass heading",
             reason="Improved goals, clean wins and concessions on forty untouched hard matches after verifying native pass contact.",
             paired_report=str((OUT/"results.json").relative_to(root)),previous_selection=str((OUT/"previous-selection.json").relative_to(root))))
    print(passed,stats,usage,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="finish":finish()
    else:evaluate(sys.argv[1])
