"""Test a match-return-trained build-out style only until the first goal on fresh hard fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from learn_outlet_match_style import OUT as PARENT
from match_analysis import score_totals
from match_store import load_match,save
from qualify_inkling import file_hash
from summarize_hard_defense_rl import compare
from test_receipt_outlet_matches import player

OUT=PARENT/"scoreless-build-out"
GROUPS={"first":list(range(19065,19085)),"second":list(range(19085,19105))}


def freeze():
    dest=OUT/"player"
    dest.mkdir(parents=True,exist_ok=True)
    policy=json.loads((PARENT/"policy.json").read_text())["rule"]
    assert policy=={"split":["progress",0],"arms":["memory","usual"]}
    src=player("usual")
    settings=json.loads((src/"features.json").read_text())
    settings["outlet_pass_intent"]=dict(remember_heading=True,scoreless_build_out=True)
    frozen_json(dest/"features.json",settings)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (dest/name).exists():
            shutil.copyfile(src/name,dest/name)
        assert (dest/name).read_bytes()==(src/name).read_bytes()
    frozen_json(OUT/"design.json",dict(seeds=GROUPS,source=file_hash(src/"features.json"),candidate=file_hash(dest/"features.json"),
      method="A fit on full-time goal difference plus half a point per clean win selected the guarded passing style when the "
      "first blocked forward lane offers a negative-gain outlet. On the previous paired games its scoring improved, but "
      "concessions rose after the opening goal. The new candidate plays this style only at 0-0. The first eligible "
      "outlet locks the style choice until a goal. Both arms then use the same incumbent tactics. Test twice on twenty "
      "previously unused paired hard seeds. Require pooled wins, clean wins and goals scored at least level, fewer goals "
      "against and no extra goals against in the second twenty. Replay every button, including all selections of passing "
      "style. Count changes, first goals, 0-0 draws and successful ground passes."))
    return dest


def run(job, root=OUT, cohorts=GROUPS, candidate=None):
    group,arm=job;dest=root/group/arm
    config=(candidate or OUT/"player") if arm=="build" else player("usual")
    play(dest,"hard","usual",cohorts[group],"frozen",None,None,None,config)
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)


def summarize(root=OUT, cohorts=GROUPS):
    from compare_dribble_pursuit import passing_stats
    scores={"usual":[],"trained":[]}
    usage=Counter()
    groups={}
    for group,seeds in cohorts.items():
        group_stats={}
        for arm in ("usual","build"):
            dest=root/group/arm;verified=json.loads((dest/"verified-decisions.json").read_text())
            assert {r["seed"] for r in verified}==set(seeds) and all(r["verified_decisions"]==3001 for r in verified)
            sample=[];events=Counter()
            for seed in seeds:
                g=load_match(dest/f"match-{seed}.json")
                sample.append(g["score"])
                first=next((r["state"]["score"] for r in g["decisions"] if sum(r["state"]["score"])),g["final_state"]["score"])
                events["scored_first"]+=first==[1,0]
                events["conceded_first"]+=first==[0,1]
                events["goalless"]+=first==[0,0]
                events.update(passing_stats(g))
                if arm!="build":
                    continue
                chosen=[r["outlet_style"] for r in g["decisions"] if "outlet_style" in r]
                assert len(chosen)<=1
                usage["games_activated"]+=bool(chosen and chosen[0]["use"])
                changed=0
                for row in g["decisions"]:
                    tag=row.get("outlet_intent")
                    if tag:
                        assert chosen[0]["use"] and row["state"]["score"]==[0,0]
                        changed+=tag["original"]!=row["reply"]
                usage["changed_games"]+=bool(changed)
                usage["changed_buttons"]+=changed
            group_stats[arm]=dict(**score_totals(sample),events=dict(events))
            scores["trained" if arm=="build" else "usual"].extend(sample)
        groups[group]=group_stats
    a,b=map(score_totals,(scores["usual"],scores["trained"]))
    c,d=groups["second"]["usual"],groups["second"]["build"]
    passed=(b["wins"]>=a["wins"] and b["clean_wins"]>=a["clean_wins"] and b["goals_for"]>=a["goals_for"]
            and b["goals_against"]<a["goals_against"] and d["goals_against"]<=c["goals_against"])
    report=dict(usual=a,build=b,groups=groups,usage=dict(usage),paired=compare(scores,"usual"),passed=passed)
    save(root/"results.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    freeze()
    if "--summary" not in sys.argv:
        jobs=[(g,m) for g in GROUPS for m in ("usual","build")]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run,jobs))
    summarize()
