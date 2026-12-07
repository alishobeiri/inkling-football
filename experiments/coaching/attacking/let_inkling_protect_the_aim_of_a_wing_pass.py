"""Keep a requested receiver visible to Inkling while the passing animation gets under way."""
from math import dist
from pathlib import Path
import sys
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import check,read,signature
from manage_a_clean_lead_on_the_wing import OUT as WING,eligible,gap_to_lane,player as wing_player
from match_store import save
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from remember_the_outlet_after_a_wing_turn import intended
from replay_box_entry_choices import fixtures
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT,projected
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine
from test_the_wing_pass_heading_at_contact import OUT as DIAGNOSTIC


OUT=WING/"hosted-aim-through-contact"
SYSTEM=("You control @ and attack right. You requested a short pass toward a supporting teammate. "
        "The pass can still be redirected before the foot contacts the ball. Decide whether to keep aiming "
        "at that teammate or use the other input. Reassess the receiver and opponents on this tick. "
        "Choose one displayed native button."+MENU_SUFFIX)


def player():
    wing=wing_player()
    plan=None
    def decide(s,usual,choose,**unused):
        nonlocal plan
        key,tag=wing(s,usual,choose)
        t=3001-s["steps_left"]
        if plan:
            n=plan["passer"]
            side,owner=s["possession"]
            near=dist(metres(s["ball"]),metres(s["ours"][n]))<1.6
            waiting=plan["request"] is None
            if (s["mode"]!="normal" or s["score"]!=plan["score"] or s["active"]!=n or
                    (side,owner)!=(0,n) and (waiting or side!=-1 or not near) or
                    waiting and t-plan["turn"]>10 or not waiting and t-plan["request"]>6):
                plan=None
        if tag:
            import re
            target=intended(key,tag["message"])
            if key=="p":
                match=re.search(r"(?:^|\s)p=short ground pass, likely #(\d+)",tag["message"])
                target=int(match.group(1)) if match else None
            if target:
                plan=dict(passer=s["active"],target=target,heading=held_key(s) if key=="p" else key,score=s["score"],
                          turn=t,request=t if key=="p" else None)
        if not plan:
            return key,tag
        if plan["request"] is None:
            if key=="p":
                plan["request"]=t
            elif key in ("s","l","h"):
                plan=None
            return key,tag
        age=t-plan["request"]
        heading=plan["heading"]
        if age<1 or key not in (*UNIT,"x") or heading==key:
            return key,tag
        b=metres(s["ball"])
        receiver=plan["target"]
        destination=projected(s,"ours",receiver,3)
        rivals=[projected(s,"theirs",j,3) for j,on in enumerate(s["theirs_active"]) if on]
        lane=gap_to_lane(b,destination,rivals)
        room=min(dist(q,destination) for q in rivals)
        labels={heading:f"keep aiming {KEY_TO_ACTION[heading].replace('_',' ')} for #{receiver}",
                key:KEY_TO_ACTION[key].replace("_"," ")}
        text=(f"@ #{plan['passer']} requested a short pass toward #{receiver} {age/10:.1f} s ago. Ball still at "
              f"the passer or within reach. #{receiver} is {dist(b,destination):.1f} m away. Nearest projected "
              f"marker {room:.1f} m from #{receiver}, {lane:.1f} m from the passing lane. "
              +" | ".join(f"{k}={labels[k]}" for k in sorted(labels)))
        selected=choose(pair(SYSTEM,text))
        check(selected in labels,"Unlisted input during the pass")
        if selected!=heading:
            plan=None
        return selected,dict(message=text,answer=selected,aim_at=receiver)
    return decide


def play(path,group):
    packet=WING/group/path.name.replace("match-","seed-")
    [r]=read(packet)["records"]
    check(r["source_sha256"]==signature(path),"Different wing match")
    if not r.get("changes"):
        save(OUT/group/packet.name,dict(records=[r]))
        return
    engine(path,group,output=OUT,select_kick=player(),eligible=eligible,full_match=True)


def main():
    while not (DIAGNOSTIC/"decision.json").exists():
        sleep(5)
    if not read(DIAGNOSTIC/"decision.json")["test_hosted"]:
        print("Physical follow-through did not transfer to both groups",flush=True)
        return
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),native=signature(DIAGNOSTIC/"decision.json"),
        method="Keep the wing prompt unchanged. Once the requested short pass has a named target, let hosted "
        "Inkling decide each conflicting movement for up to six ticks. End the reminder after a changed "
        "choice, loss of control, departure of the ball or timeout. Compare with both wing alone and "
        "established play at full time. Require both development groups to pass both comparisons."))
    passed=True
    for group in ("public","archived"):
        paths=fixtures()[group]
        cache=cached_player(paths[0].parent)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(rows)==len(paths) and all(r["decisions"]==3001 for r in rows),"Incomplete full matches")
        controls=[]
        for r in rows:
            [w]=read(WING/group/f"seed-{r['seed']}.json")["records"]
            check(w.get("tick")==r.get("tick"),"Different prefix")
            first=next((i+w.get("tick",0) for i,(a,b) in enumerate(zip(w.get("buttons",""),r.get("buttons",""),strict=True))
                        if a!=b),None)
            if first is not None:
                check(any(v["tick"]==first and "aim_at" in v["votes"] for v in r["changes"]),"Different first change")
            controls.append(dict(seed=r["seed"],current=w["challenger"],challenger=r["challenger"],first_changed_frame=first))
        base,wing=comparison(rows),comparison(controls)
        counts=sum("aim_at" in v["votes"] for r in rows for v in r.get("changes",[]))
        save(OUT/(group+"-scorecard.json"),dict(established=base,wing_alone=wing,offers=counts))
        print(group,counts,base["totals"],wing["passed"],flush=True)
        passed &= base["passed"] and wing["passed"]
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        play(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
