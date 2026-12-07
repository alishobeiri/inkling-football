"""Describe what a defender's proposed movement does relative to the shooter and other runners."""
from math import dist, hypot

from hard_danger_receipt_pack import PACK, STUDY, write_frozen
from hard_evals import check, read, verified_game
from hard_event_metrics import screened
from phase_controls import keys_for
from short_pass_projection import UNIT
from shot_preparation import metres


def distances(point, carrier):
    length=hypot(-54.4-carrier[0],carrier[1])
    along=((-54.4-carrier[0])*(point[0]-carrier[0])-carrier[1]*(point[1]-carrier[1]))/max(.01,length)
    return dist(point,carrier), along


def describe(state, usual):
    carrier=state["possession"][1]
    n=state["active"]
    target=metres(state["theirs"][carrier])
    me=metres(state["ours"][n])
    others=[(dist(metres(p),target),i) for i,p in enumerate(state["ours"]) if i and i!=n and state["ours_active"][i]]
    gap,j=min(others)
    cover=[i for i in range(1,len(state["ours"])) if state["ours_active"][i] and screened(state,i,carrier)]
    line=("Our shot screen includes "+", ".join(f"#{i}" for i in cover)+".") if cover else "The shooting lane is open."
    rival=min((dist(me,metres(p)),i) for i,p in enumerate(state["theirs"]) if i and i!=carrier and state["theirs_active"][i])
    token=keys_for(True,True)[usual].replace("_"," ")
    current,depth=distances(me,target)
    meaning=f"continue the current defensive play with {token}"
    if usual in UNIT:
        projected=tuple(v+u for v,u in zip(me,UNIT[usual]))
        sep,inside=distances(projected,target)
        side="toward our goal" if inside>=depth else "away from our goal"
        meaning=(f"move {token} with @ under manual control. One metre that way takes @ {side} relative to "
                 f"the carrier and changes separation from {current:.1f} to {sep:.1f} m if the carrier stays put")
    choices={usual:meaning, "c":"let the press steer @ toward the carrier for 0.4 s",
             "b":"send an AI teammate to chase for 0.4 s while @ stays under manual control",
             "w":"take control of the defender the game selects. Our formation continues moving"}
    return (f'{state["score"][0]}–{state["score"][1]}. Their #{carrier} receives {dist(target,(-54.4,0)):.0f} m '
            f'from goal. @ #{n} is {current:.1f} m from the carrier. Other defender #{j} is {gap:.1f} m away. '
            f'{line} The nearest additional attacker to @ is #{rival[1]}, {rival[0]:.1f} m from @. ' +
            " | ".join(f"{k}={v}" for k,v in choices.items()))


def main():
    grouped={}
    for c in read(PACK/"situations.json"):
        grouped.setdefault(c["seed"],[]).append(c)
    result={}
    for seed,cases in grouped.items():
        path=next(STUDY.glob(f"screen-*/challenger/match-{seed}.json"))
        rows=verified_game(path.parent,seed)["decisions"]
        for c in cases:
            row=rows[c["tick"]]
            check(set(c["buttons"])=={row["reply"],"c","b","w"},"Different action set")
            result[c["id"]]=describe(row["state"],row["reply"])
    write_frozen(PACK.parent/"defensive-jobs.json",result)


if __name__=="__main__":
    main()
