"""Replay the coach's example at receipt, then test on independent medium matches."""
from pathlib import Path
from random import Random
import json
import os
import shutil
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,CACHE
from compare_regain_first_headings import player as reference, run
from compare_space_before_pass import OUT as BASE,engine
from evaluate_inkling import DecisionCache
from match_store import save
from receive_in_motion import SYSTEM,choice

OUT=BASE/"coached-receiver-movement"
MODES=("usual","turn","continue")
SEEDS={"development":list(range(18005,18025)),"confirmation":list(range(18025,18045))}
CARD=ROOT/"runs/coaching/pairs/medium-17671-988.json"
CLOSING=os.environ.get("COACH_CLOSING_PRESSURE")=="1"
if CLOSING:
    from closing_receiver_pressure import COACH,NEUTRAL,choice as closing_choice
    OUT=OUT/"closing-pressure"
    MODES=("usual","neutral","coach")
    SEEDS={"development":list(range(18045,18065)),"confirmation":list(range(18065,18085))}


def player(mode):
    base=reference("space")
    if mode=="usual":
        return base
    target=OUT/"players"/mode
    target.mkdir(parents=True,exist_ok=True)
    fs=json.loads((base/"features.json").read_text())
    if CLOSING:
        fs["passing_target_comparison"].update(moving_receipt="turn",moving_receipt_closing=True,
            moving_receipt_system=COACH if mode=="coach" else NEUTRAL)
    else:
        fs["passing_target_comparison"].update(moving_receipt=mode,moving_receipt_system=SYSTEM)
    frozen_json(target/"features.json",fs)
    for name in ("tactics.txt","sampler-checkpoint.txt"):
        if not (target/name).exists():
            shutil.copyfile(base/name,target/name)
        assert (target/name).read_bytes()==(base/name).read_bytes()
    return target


def sample(rows,seed):
    eligible=[]
    for i,r in enumerate(rows[:-300]):
        if r.get("target_comparison") or (eligible and i-eligible[-1]<20):
            continue
        cue=closing_choice(rows,i,r["reply"]) if CLOSING else choice(rows,i,r["reply"],"turn")
        if cue:
            eligible.append(i)
    return Random(38451+seed).choice(eligible) if eligible else None


def compare():
    from dotenv import load_dotenv
    OUT.mkdir(exist_ok=True,parents=True)
    for m in MODES:
        player(m)
    card=json.loads(CARD.read_text())
    original=ROOT/card["match"]
    paths=[p for d in (BASE,BASE/"receiver-place") for p in sorted((d/"development/usual").glob("match-*.json"))]
    assert len({p.name for p in [original,*paths]})==41
    design=dict(seeds=SEEDS,system=SYSTEM,archives=list(map(str,paths)),coached_seed=card["seed"],
        coached_tick=card["decision"]+34,method=
        "Begin the coaching replay at the first observed possession of #4 following #3's pass in A, holding the "
        "incoming pass and the entire history fixed. Separately, pick one first controlled receipt from a teammate's "
        "pass per independent medium game. A marker must be within 6.5 metres and a reachable heading must offer at "
        "least two metres of projected room. Use only visible observations. Compare the incumbent with the choice "
        "of carrying immediately and with the same initial choice plus the option to maintain the run for up to "
        "half a second while it stays clear. Inkling chooses every action. Compare verified 30-second outcomes, "
        "immediate opponent possession, and receiver movement while continuously in possession during the first "
        "0.6 seconds. The coaching example is excluded from all independent totals. Advance arms that change at "
        "least four openings to 20 fresh full matches, with a strict increase in clean wins or reduced concessions, "
        "no decline in wins or clean wins, no extra goals conceded, and at least 90 percent of incumbent scoring. "
        "Confirm qualifying changes on 20 more seeds, then official medium. Hard requires 20 official clean wins.")
    if CLOSING:
        design.update(system=[NEUTRAL,COACH],method=
            "Repeat the coached reception, keeping the pass into #4 unchanged. Compare the incumbent, a neutral "
            "instruction, and a coaching instruction to move with the first touch. Both prompt variants see exactly "
            "the same two actions and forecast of how close a rival will come if the receiver slows on the ball. "
            "Use a single first-touch decision when the projected gap falls below 2 m and the marker is closing, "
            "or below 1 m. Inkling chooses every button. Use one random eligible receipt in each independent "
            "archived game. Report carried distance for the first 0.6s, opponent control within 2s, and goals "
            "through 30s. A minimum of four changed opening buttons advances an arm to full games. Require more "
            "clean wins or fewer concessions, with no fewer wins or clean wins, no extra goals against, and at "
            "least 90% of scored goals. Confirm on 20 further medium matches before fresh official qualification. "
            "Hard play requires twenty official medium clean wins.")
    frozen_json(OUT/"design.json",design)
    load_dotenv(ROOT/".env")
    cache=DecisionCache(CACHE,"",(original.parent/"sampler-checkpoint.txt").read_text().strip())
    try:
        for group,files in (("coached",[original]),("branches",paths)):
            cases=collect(files,group,cache,OUT,__file__)
            report={}
            for m in MODES:
                arms=[r["arms"][m] for r in cases]
                report[m]=dict(n=len(cases),changed=sum(a["buttons"][0]!=r["arms"]["usual"]["buttons"][0] for a,r in zip(arms,cases)),
                    carried_metres_first_06s=round(sum(a["carried_first_06s"] for a in arms)/max(1,len(arms)),3),
                    opponent_within_2s=sum(a["end"][1]=="opponent" and a["end"][0]<=20 for a in arms),
                    goals=[sum(a["goals"][k] for a in arms) for k in (0,1)])
            save(OUT/(group+".json"),report)
            print(group,report,flush=True)
    finally:
        cache.db.close()
    modes=["usual",*[m for m in MODES[1:] if report[m]["changed"]>=4]]
    if len(modes)<2:
        return
    for stage in SEEDS:
        best=run(stage,modes,OUT,SEEDS,player)
        if best is None:
            return
        modes=["usual",best]
    from qualify_defensive_trials import qualification
    from qualify_inkling import twenty_clean_wins
    p,m=qualification(OUT/"confirmation"/best,"medium")
    save(OUT/"qualification.json",dict(path=str(p),result=m))
    if m["passed"] and twenty_clean_wins(m["scores"]):
        p,h=qualification(p,"hard")
        save(OUT/"hard-qualification.json",dict(path=str(p),result=h))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        group=sys.argv[3]
        event=(lambda rows,seed:json.loads(CARD.read_text())["decision"]+34) if group=="coached" else sample
        engine(Path(sys.argv[2]),group,output=OUT,modes=MODES,policy=player,sample_event=event,
               phase_tag="moving_receipt",receipt_metrics=True)
    else:
        compare()
