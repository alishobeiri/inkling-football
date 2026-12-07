"""Test an optional, goal-side recovery movement with the hosted player on matched hard fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT, play
from match_analysis import score_totals
from match_store import load_match, save
from probe_turnover_duel import OUT as STUDY
from qualify_outlet_pass_memory import GROUPS as ARCHIVED,OUT as PREVIOUS
from summarize_hard_defense_rl import compare
from test_receipt_outlet_matches import player
from turnover_duel import SYSTEM

OUT=STUDY/"hosted-cover"
FRESH={"fresh-first":list(range(19025,19045)),"fresh-second":list(range(19045,19065))}
GROUPS={**ARCHIVED,**FRESH}


def source():
    parent=player("usual")
    dest=OUT/"player"
    dest.mkdir(parents=True,exist_ok=True)
    rule=json.loads((STUDY/"conditional-policy.json").read_text())["rule"]
    assert rule=={"split":["depth",18],"arms":["cover","usual"]}
    config=json.loads((parent/"features.json").read_text())
    config["turnover_cover"]={"depth":rule["split"][1]}
    frozen_json(dest/"features.json",config)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():
            shutil.copyfile(parent/name,dest/name)
        assert (dest/name).read_bytes()==(parent/name).read_bytes()
    frozen_json(OUT/"design.json",dict(groups=GROUPS,system=SYSTEM,
        method="The fixed five-button script failed its faster-recovery requirement. Test a separate hosted choice: "
        "after an own-half loss inside the learned depth threshold, show the usual button and the goal-side route. "
        "For up to five ticks renew the option when the same carrier and defender still contest the ball. Stop if the "
        "agent rejects the offered cover or the assignment ends. Every action is chosen by the hosted player. "
        "First use forty paired complete hard fixtures that did not contribute to the defensive replay fit or screen. "
        "For a new-seed qualification require fewer concessions, more clean wins, no fewer wins and at least 95% of "
        "original scoring. For promotion require another forty fresh matched games meeting the same conditions and "
        "no extra concessions in the last twenty. Verify every recorded native observation and sampled action."))
    return dest


def folder(group,arm):
    if group in ARCHIVED and arm=="usual":
        return PREVIOUS/group/"usual"
    return OUT/group/arm


def play_arm(group,arm):
    dest=folder(group,arm)
    if arm=="usual" and group in ARCHIVED:
        assert (dest/"verified-decisions.json").exists()
        return
    play(dest,"hard","usual",GROUPS[group],"frozen",None,None,None,source() if arm=="cover" else player("usual"))
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)


def results(groups,name):
    series={"usual":[],"trained":[]}
    strata={}
    usage=Counter()
    for group in groups:
        group_scores={}
        for arm in ("usual","cover"):
            dest=folder(group,arm)
            verified=json.loads((dest/"verified-decisions.json").read_text())
            assert {r["seed"] for r in verified}==set(GROUPS[group])
            scores=[]
            for seed in GROUPS[group]:
                g=load_match(dest/f"match-{seed}.json")
                scores.append(g["score"])
                if arm=="cover":
                    changed=[]
                    for i,row in enumerate(g["decisions"]):
                        if (tag:=row.get("turnover_cover")):
                            usage["offered"]+=1
                            if row["reply"]!=tag["original"]:
                                assert row["reply"]==tag["cover"]
                                changed.append(i)
                    usage["changed_buttons"]+=len(changed)
                    usage["changed_games"]+=bool(changed)
            series["trained" if arm=="cover" else "usual"].extend(scores)
            group_scores[arm]=score_totals(scores)
        strata[group]=group_scores
    old,new=map(score_totals,(series["usual"],series["trained"]))
    qualified=(new["goals_against"]<old["goals_against"] and new["clean_wins"]>old["clean_wins"]
               and new["wins"]>=old["wins"] and new["goals_for"]>=.95*old["goals_for"])
    if name=="fresh":
        final=strata["fresh-second"]
        qualified &=final["cover"]["goals_against"]<=final["usual"]["goals_against"]
    report=dict(usual=old,cover=new,groups=strata,paired=compare(series,"usual"),usage=dict(usage),qualified=qualified)
    save(OUT/(name+".json"),report)
    print(name,json.dumps(report),flush=True)
    return qualified


if __name__=="__main__":
    source()
    group=sys.argv[1]
    if group=="screen":
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda g:play_arm(g,"cover"),ARCHIVED))
        results(ARCHIVED,"screen")
    elif group=="fresh":
        assert json.loads((OUT/"screen.json").read_text())["qualified"]
        with ThreadPoolExecutor(2) as pool:
            for g in FRESH:
                list(pool.map(lambda arm:play_arm(g,arm),("usual","cover")))
        results(FRESH,"fresh")
    else:
        raise ValueError(group)
