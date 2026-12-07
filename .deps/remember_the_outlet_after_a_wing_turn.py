"""Give Inkling its intended receiver back on the next tick after turning toward support."""
from math import dist
from pathlib import Path
import re
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,read,signature
from manage_a_clean_lead_on_the_wing import OUT as WING,eligible,gap_to_lane,player as wing_player
from match_store import save
from onside_passing import POWER,margin
from outlet_pass_intent import pair
from passing_targets import held_key
from phase_controls import keys_for
from replay_box_entry_choices import fixtures
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT,projected,ranked_receivers
from shot_preparation import M,metres
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine


OUT=WING/"remember-the-receiver"
SYSTEM=("You control @ in a single-player match and attack right. You turned to face a supporting teammate "
        "on the previous tick. Decide whether to play the short ground pass now or take another action. "
        "Use the open lane, the receiving player's space and the current pressure on @. A pass uses the "
        "direction held at contact. Choose one available button."+MENU_SUFFIX)
NAMES=keys_for(True,True,True)


def intended(key,text):
    if key in UNIT:
        match=re.search(r"(?:^|\s)"+key+r"=face [^|,]+ for a short pass, likely #(\d+)",text)
        if match:
            return int(match.group(1))


def follow(s,usual,heading,receiver):
    if usual=="p" or held_key(s)!=heading or not s["ours_active"][receiver] or margin(s,receiver)>-.4:
        return
    ranked=ranked_receivers(s,heading,4,M*POWER["p"])
    if not ranked or ranked[0][1]!=receiver:
        return
    b=metres(s["ball"])
    target=projected(s,"ours",receiver,5)
    space=[projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on]
    lane=gap_to_lane(b,target,space)
    room=min(dist(p,target) for p in space)
    if not 4<=dist(b,target)<=23 or lane<1.4 or room<2:
        return
    labels={"p":f"short pass while facing #{receiver}",usual:NAMES[usual].replace("_"," ")}
    return (f"Winning {s['score'][0]}–0. @ #{s['active']} just turned {NAMES[heading].replace('_',' ')} "
            f"toward #{receiver} and still controls the ball. #{receiver} remains onside, {dist(b,target):.1f} m "
            f"away and {target[0]-b[0]:+.1f} m upfield of @. Nearest marker to the projected passing lane "
            f"{lane:.1f} m, to #{receiver} {room:.1f} m, to @ {min(dist(b,p) for p in space):.1f} m. "
            +" | ".join(f"{k}={labels[k]}" for k in sorted(labels)))


def player():
    wing=wing_player()
    pending=None
    def decide(s,usual,choose,**unused):
        nonlocal pending
        old,pending=pending,None
        key,tag=wing(s,usual,choose)
        if old:
            tick,n,heading,receiver=old
            if s["steps_left"]==tick-1 and s["active"]==n and eligible(s,usual):
                text=follow(s,key,heading,receiver)
                if text:
                    check(tag is None,"The wing prompt was already active")
                    answer=choose(pair(SYSTEM,text))
                    check(answer in (key,"p"),"Unlisted follow-up action")
                    return answer,dict(message=text,answer=answer,follow=receiver)
        if tag:
            target=intended(key,tag["message"])
            if target:
                pending=(s["steps_left"],s["active"],key,target)
        return key,tag
    return decide


def play(path,group):
    src=WING/group/path.name.replace("match-","seed-")
    [r]=read(src)["records"]
    check(r["source_sha256"]==signature(path),"Wrong source match")
    dest=OUT/group/src.name
    if not any(intended(v["key"],v["votes"]["message"]) for v in r.get("changes",[])):
        save(dest,dict(records=[r]))
        return
    engine(path,group,output=OUT,full_match=True,eligible=eligible,select_kick=player())


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(WING/"design.json"),
        method="Run the identical wing player. Carry the chosen supporting player's shirt and intended heading "
        "to the next tick only. Offer its ordinary button or a short pass if the same outfielder has the ball, "
        "is now facing that same onside receiver and the projected lane remains open. Inkling chooses every "
        "action. Compare full-time paired results both against wing coaching alone and against the established "
        "player. Require both comparisons to pass in each full development group."))
    passed=True
    for group in ("public","archived"):
        while not (WING/(group+"-scorecard.json")).exists():
            sleep(5)
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(rows)==len(paths) and all(r["decisions"]==3001 for r in rows),"Incomplete games")
        contrasts=[]
        offered=changed=0
        for result in rows:
            [w]=read(WING/group/f"seed-{result['seed']}.json")["records"]
            check(result.get("tick")==w.get("tick") and result["current"]==w["current"],"Different common prefix")
            start=w.get("tick",0)
            a,b=w.get("buttons",""),result.get("buttons","")
            check(len(a)==len(b),"Different action tape length")
            first=next((i+start for i,(k,l) in enumerate(zip(a,b,strict=True)) if k!=l),None)
            votes=[v for v in result.get("changes",[]) if "follow" in v["votes"]]
            offered+=len(votes)
            changed+=sum(v["original"]!=v["key"] for v in votes)
            if first is not None:
                check(any(v["tick"]==first and v["key"]=="p" for v in votes),"First change outside follow-up prompt")
            contrasts.append(dict(seed=result["seed"],current=w["challenger"],challenger=result["challenger"],
                                  first_changed_frame=first))
        base,wing=comparison(rows),comparison(contrasts)
        save(OUT/(group+"-scorecard.json"),dict(established=base,wing_alone=wing,offers=offered,accepted_passes=changed))
        passed &= base["passed"] and wing["passed"]
        print(group,offered,changed,base["totals"],wing["passed"],flush=True)
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
