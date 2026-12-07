"""Compare the uncoached geometry and the coaches' contact-first instruction in full hard matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,shutil,subprocess,sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from match_analysis import score_totals
from match_store import load_match,save
from probe_lead_receptions import OUT as STUDY
from qualify_inkling import file_hash
from replay_hosted_reception_choices import CONFIGS, OUT as HOSTED
from sampling_protocol import MENU_SUFFIX
from summarize_hard_defense_rl import compare
from test_receipt_outlet_matches import player

OUT=STUDY/"full-matches"
GROUPS={"first":list(range(19145,19165)),"second":list(range(19165,19185))}
CONFIRM={"third":list(range(19185,19205)),"fourth":list(range(19205,19225))}
COACHED=("You control @ and protect a clean lead. Compare your projected body-to-ball distance with the nearest rival's "
         "distance to the contact point. Keep the headings that let you reach the ball. When two headings give similar "
         "access, take the one with the clearer exit for your next touch. Treat small differences in either estimate as "
         "ties. Choose one displayed movement."+MENU_SUFFIX)


def read(p):return json.loads(p.read_text())


def source(name):
    base=player("usual")
    if name=="usual":return base
    dest=OUT/"players"/name;dest.mkdir(parents=True,exist_ok=True)
    selected=read(HOSTED/"development-choice.json")["selected"]
    if selected is None:raise RuntimeError("Hosted training returned no promising direction prompt")
    cfg=CONFIGS[selected].copy()
    if name=="coached":cfg["system"]=COACHED
    else:assert name=="geometry"
    fs=read(base/"features.json");fs["lead_contact"]=cfg
    frozen_json(dest/"features.json",fs)
    for n in ("tactics.txt","sampler-checkpoint.txt"):
        if not (dest/n).exists():shutil.copyfile(base/n,dest/n)
        assert (dest/n).read_bytes()==(base/n).read_bytes()
    return dest


def design():
    OUT.mkdir(exist_ok=True)
    coach=STUDY/"coaching"
    assert all((coach/f"{m}.txt").exists() for m in ("astra","fable"))
    frozen_json(OUT/"design.json",dict(groups=GROUPS,confirm=CONFIRM,config={m:file_hash(source(m)/"features.json")
        for m in ("usual","geometry","coached")},coach_documents={m:file_hash(coach/(m+".txt")) for m in ("astra","fable")},
        method="Full-match test of a choice, rather than imposing the offline policy. The hosted development screen "
        "selects the direction menu and the coaches supply a second instruction for the same buttons and geometry. "
        "Use forty previously unused matched hard fixtures, reporting both groups. The native short-run benchmark is "
        "diagnostic because all subsequent inputs are fixed; full-match decisions react at every tick. Select only a "
        "player with no fewer wins or clean wins, no more goals conceded, and at least 95 percent of scoring, with a "
        "strict gain in goals against or clean wins. Rank by clean wins, goals against, then goal difference. Use forty "
        "additional paired fresh seeds for an independent confirmation. Promotion requires the same direction of benefit "
        "on confirmation and pooled scoring at least 95% of control. Independently verify each simulated observation, "
        "complete match and sampled native button."))


def run(job):
    group,name,seeds=job;dest=OUT/group/name
    play(dest,"hard","usual",seeds,"frozen",None,None,None,source(name))
    subprocess.run([str(ROOT/".football/bin/python"),str(ROOT/".deps/play_hard_defense_rl.py"),"--verify",str(dest)],check=True)


def summarize(groups,modes):
    scores={m:[] for m in modes};usage={m:Counter() for m in modes};strata={}
    for grp,seeds in groups.items():
        strata[grp]={}
        for m in modes:
            d=OUT/grp/m;ver=read(d/"verified-decisions.json")
            assert {r["seed"] for r in ver}==set(seeds) and all(r["verified_decisions"]==3001 for r in ver)
            raw=[]
            for seed in seeds:
                game=load_match(d/f"match-{seed}.json");raw.append(game["score"])
                offered=changed=0
                for row in game["decisions"]:
                    tag=row.get("lead_contact")
                    if tag:
                        assert row["reply"] in tag["options"] and row["state"]["score"][0]>0 and row["state"]["score"][1]==0
                        offered+=1;changed+=tag["original"]!=row["reply"]
                usage[m].update(offers=offered,changed=changed,changed_games=bool(changed))
            assert raw==read(d/"summary.json")["scores"]
            strata[grp][m]=score_totals(raw);scores[m].extend(raw)
    return dict(overall={m:score_totals(s) for m,s in scores.items()},groups=strata,usage=usage,
                paired={m:compare({"usual":scores["usual"],"trained":scores[m]},"usual") for m in modes if m!="usual"})


def eligible(new,old):
    return (new["wins"]>=old["wins"] and new["clean_wins"]>=old["clean_wins"] and new["goals_against"]<=old["goals_against"]
            and new["goals_for"]>=.95*old["goals_for"] and (new["goals_against"]<old["goals_against"] or new["clean_wins"]>old["clean_wins"]))


if __name__=="__main__":
    design();confirm="--confirm" in sys.argv
    groups=CONFIRM if confirm else GROUPS
    modes=("usual",read(OUT/"screen.json")["selected"]) if confirm else ("usual","geometry","coached")
    if None in modes:raise ValueError("No full-match challenger qualified")
    jobs=[(grp,m,seeds) for grp,seeds in groups.items() for m in modes]
    with ThreadPoolExecutor(4) as pool:list(pool.map(run,jobs))
    result=summarize(groups,modes);a=result["overall"]["usual"]
    candidates=[m for m in modes if m!="usual" and eligible(result["overall"][m],a)]
    def priority(m):
        v=result["overall"][m];return v["clean_wins"],-v["goals_against"],v["goals_for"]-v["goals_against"]
    result["selected"]=max(candidates,key=priority) if candidates else None
    save(OUT/("confirmation.json" if confirm else "screen.json"),result)
    print(json.dumps(result),flush=True)
