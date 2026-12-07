"""Test one-tick pressure after a switch only while leading, on fresh paired fixtures."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import sys

from compare_hard_archives import ARMS, first_changes
from compare_dribble_pursuit import ROOT, eligible, play
from match_store import load_match, save
from qualify_inkling import file_hash
from switch_followup import transferred

OUT = ROOT/"runs/hard-development/leading-after-switch"
SEEDS = {"development":{"hard":list(range(15565,15585)),"medium":list(range(15565,15575))},
         "confirmation":{"hard":list(range(15605,15645)),"medium":list(range(15605,15625))}}


def prepare():
    usual=ARMS["usual"]
    folder=OUT/"player"
    folder.mkdir(parents=True,exist_ok=True)
    for name in ("sampler-checkpoint.txt","tactics.txt"):
        if not (folder/name).exists():shutil.copyfile(usual/name,folder/name)
        assert file_hash(usual/name)==file_hash(folder/name)
    fs=json.loads((usual/"features.json").read_text())
    assert "switch_followup" not in fs
    fs["switch_followup"]="protect_lead"
    if (folder/"features.json").exists():assert fs==json.loads((folder/"features.json").read_text())
    else:save(folder/"features.json",fs)
    design=dict(seeds=SEEDS,source=file_hash(usual/"features.json"),candidate=file_hash(folder/"features.json"),
                method="Use the identical handoff trigger and attacking player. Only immediately after a successful switch while leading, prescribe the native press for one tick, then release. Require at least as many hard wins and clean wins, no more conceded, at least 90% scoring, and strictly fewer concessions or more clean wins. Use the existing medium safeguards and repeat on a separate 40 hard and 20 medium. Verify every press against the actual score and transfer.")
    if (OUT/"design.json").exists():assert design==json.loads((OUT/"design.json").read_text())
    else:save(OUT/"design.json",design)
    return folder


def run(stage):
    alt=prepare()
    if stage=="confirmation":
        assert json.loads((OUT/"development.json").read_text())["selected"]=="protect_lead"
    sources={"usual":ARMS["usual"],"protect_lead":alt}
    summary={m:{} for m in sources}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(play,OUT/stage/level/m,level,"usual",seeds,"scoreboard_pressure",None,None,None,source):(level,m)
              for level,seeds in SEEDS[stage].items() for m,source in sources.items()}
        for job in as_completed(jobs):
            level,m=jobs[job]
            s=summary[m][level]=job.result()
            print(level,m,[s[k] for k in ("wins","clean_wins","goals_for","goals_against")],flush=True)
    for level,seeds in SEEDS[stage].items():
        paired=first_changes(OUT/stage/level/"usual",OUT/stage/level/"protect_lead",seeds)
        assert all(e["after"]=="c" for e in paired)
        presses,unpressed=0,0
        for seed in seeds:
            g=load_match(OUT/stage/level/"protect_lead"/f"match-{seed}.json")
            rows=g["decisions"]
            for i,r in enumerate(rows):
                transfer=transferred(rows,i)
                a,b=r["state"]["score"]
                assert (r["action"]=="pressure") == (transfer and a>b)
                if r["action"]=="pressure":
                    presses+=1
                    if i+1<len(rows) and "pressure" in rows[i+1]["state"]["sticky"]:
                        assert rows[i+1]["action"]=="release_pressure"
                elif transfer:unpressed+=1
        summary["protect_lead"][level]["choices"]=dict(changed=len(paired),presses=presses,other_transfers=unpressed)
    h,u=(summary[m]["hard"] for m in ("protect_lead","usual"))
    promoted=eligible(summary["protect_lead"],summary["usual"]) and (h["clean_wins"]>u["clean_wins"] or h["goals_against"]<u["goals_against"])
    selected="protect_lead" if promoted else None
    save(OUT/(stage+".json"),dict(results=summary,selected=selected))
    print("selected",selected,flush=True)


if __name__=="__main__":run(sys.argv[1])
