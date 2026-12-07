"""Let Inkling protect a second-half lead using space on the wing and a visible supporting player."""
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_eval_metrics import comparison
from hard_evals import TRIALS,check,identity,read,signature
from match_store import save
from onside_passing import POWER,margin
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import PARENT,fixtures
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT,projected,ranked_receivers
from shot_preparation import M,metres
from tactical_context import direction
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import engine


OUT=TRIALS/"manage-a-clean-lead-on-the-wing-v1"
SYSTEM=("You control @ and attack right. You have a second-half lead and a clean sheet. Keep the ball if the route "
    "to goal is blocked. Carry toward their corner if there is space. Turn back toward support if the defender "
    "closes the lane. Finish or cross if a teammate can get there cleanly. A direction stays held; a short pass "
    "uses your heading at contact. Choose one displayed native button for this tick."+MENU_SUFFIX)


def eligible(s,usual):
    n=s["active"]
    x,y=metres(s["ball"])
    return (s["steps_left"]<=1500 and s["score"][0]>0 and s["score"][1]==0 and s["mode"]=="normal" and
            n>0 and s["possession"]==[0,n] and x>=5 and abs(y)>=10)


def gap_to_lane(a,b,opponents):
    dx,dy=b[0]-a[0],b[1]-a[1]
    length=max(.01,dx*dx+dy*dy)
    def gap(p):
        t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length))
        return dist(p,(a[0]+t*dx,a[1]+t*dy))
    return min(map(gap,opponents))


def menus(s,usual):
    n=s["active"]
    b=metres(s["ball"])
    opponents=[projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on]
    held=held_key(s)
    labels={usual:KEY_TO_ACTION.get(usual,usual).replace("_"," ")}
    wing=1 if b[1]>0 else -1
    forward=[]
    for key in ("6","3" if wing>0 else "9","9" if wing>0 else "3"):
        ux,uy=UNIT[key]
        end=(b[0]+ux*5,b[1]+uy*5)
        if end[0]>=M-.6 or abs(end[1])>=34.5:
            continue
        space=min(dist(p,end) for p in opponents)
        lane=gap_to_lane(b,end,opponents)
        forward.append((min(lane+1,space)+.07*wing*end[1],key,space,lane))
    if forward:
        _,key,room,lane=max(forward)
        labels[key]=f"carry {KEY_TO_ACTION[key].replace('_',' ')}, nearest marker {room:.0f} m from the point 5 m ahead"
    # Check who the engine is likely to select on each heading. Surface only a ground outlet
    # with a usable passing lane and an onside supporting outfielder.
    support=[]
    for key in UNIT:
        ranked=ranked_receivers(s,key,4,M*POWER["p"])
        if not ranked:
            continue
        _,receiver,_=ranked[0]
        if not receiver or margin(s,receiver)>-.4:
            continue
        target=projected(s,"ours",receiver,5)
        length=dist(b,target)
        if not (4<=length<=23 and target[0]<=b[0]+3):
            continue
        lane=gap_to_lane(b,target,opponents)
        space=min(dist(p,target) for p in opponents)
        if lane<1.4 or space<2:
            continue
        support.append((min(lane,5)+.35*min(space,7)-.03*length+.4*(held==key),key,receiver,lane,space))
    if support:
        _,key,receiver,lane,space=max(support)
        choice="p" if key==held else key
        label="short ground pass" if choice=="p" else "face "+KEY_TO_ACTION[key].replace("_"," ")+" for a short pass"
        labels[choice]=f"{label}, likely #{receiver}, nearest marker {space:.0f} m from receiver and {lane:.0f} m from lane"
    if len(labels)<2:
        return
    time=(s["steps_left"]*90/3000)
    room=min(dist(b,p) for p in opponents)
    text=(f'Winning {s["score"][0]}–0 with {time:.0f} match minutes left. @ #{n} has the ball '
        f'{M-b[0]:.0f} m from their goal line and {max(0,35-abs(b[1])):.0f} m from the near touchline. '
        f'Closest projected marker {room:.0f} m. Heading {KEY_TO_ACTION[held].replace("_"," ") if held else "none"}; '
        f'sprint {"on" if "sprint" in s["sticky"] else "off"}. '+ " | ".join(f"{k}={labels[k]}" for k in sorted(labels)))
    return text,labels


def player():
    available=0
    def decide(s,usual,choose,**unused):
        nonlocal available
        tick=3001-s["steps_left"]
        if tick<available or not eligible(s,usual):
            return usual,None
        result=menus(s,usual)
        if not result:
            return usual,None
        text,labels=result
        key=choose(pair(SYSTEM,text))
        check(key in labels,"Input outside the wing menu")
        # A turn to set up a short pass needs a chance to be followed by the pass.
        available=tick+(3 if "for a short pass" in labels[key] else 8)
        return key,dict(message=text,answer=key)
    return decide


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(coaching=signature(Path(__file__)),base=identity(PARENT/"players/current"),
        runner=signature(Path(engine.__code__.co_filename)),
        fixtures={k:[str(p) for p in groups[k]] for k in ("public","archived")},
        method="Offer hosted Inkling its usual action, a measured forward carry lane and an onside short "
        "outlet or the direction to face for that pass. Only in the second half when winning to nil on "
        "the attacking wing. Reassess three ticks after turning toward the outlet and eight after other "
        "buttons. Replay both full trajectories to the final whistle, including unchanged games. Compare "
        "all 40 public and all 60 separate seeded kickoffs. Require both standard full-time gates."))
    passed=True
    for group in ("public","archived"):
        paths=groups[group]
        cache=cached_player(paths[0].parent)
        try:
            rows=collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len(rows)==len(paths) and len({r["seed"] for r in rows})==len(paths) and all(r["decisions"]==3001 for r in rows),
              "Missing full match")
        report=comparison(rows)
        save(OUT/(group+"-scorecard.json"),dict(report=report,offers=sum(len(r.get("changes",[])) for r in rows)))
        print(group,report["totals"],report["passed"],flush=True)
        passed &= report["passed"]
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,select_kick=player(),full_match=True,eligible=eligible)
    else:
        main()
