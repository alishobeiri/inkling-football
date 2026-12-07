"""Let hosted Inkling pick the replayed first button using only the pre-action state."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import dist, hypot

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from match_store import load_match, save
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from protected_pass import turn
from replay_unreleased_clearances import OUT
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from test_receipt_outlet_matches import STUDY, player


SYSTEM=("You control @ in your own half and attack right. An opponent can tackle during a kick. "
        "Compare the two passing routes with the space to take a moving touch. Keep the longer ball "
        "when it buys safe territory. Turn into space when the defender cannot follow that touch. "
        "Choose one displayed button."+MENU_SUFFIX)


def menu(rows,i,original,move):
    s=rows[i]["state"];n=s["active"];ball=metres(s["ball"]);me=metres(s["ours"][n])
    rivals=[j for j,on in enumerate(s["theirs_active"]) if on]
    now=min(dist(me,metres(s["theirs"][j])) for j in rivals)
    u,v=metres(s["ours_direction"][n]);stride=max(.25,min(.75,hypot(u,v)))
    dx,dy=UNIT[move];dest=me[0]+2*u+2*stride*dx,me[1]+2*v+2*stride*dy
    space=min(dist(dest,projected(s,"theirs",j,4)) for j in rivals)
    head=held_key(s);options={}
    for key in (original,"p"):
        target=route(s,head,key) if head else None
        desc=KEY_TO_ACTION[key].replace("_"," ")
        if target:
            desc+=(f" projects to #{target['shirt']} ({target['role']}), {target['gain']:+.0f} m upfield, "
                   f"{target['lane']:.1f} m clearance along the lane, {target['room']:.1f} m room on arrival")
            if target["offside"]:desc+=", offside risk"
        else:desc+=" with uncertain recipient"
        options[key]=desc
    options[move]=f"turn {KEY_TO_ACTION[move].replace('_',' ')}; nearest defender projects {space:.1f} m from you in 0.4 s"
    order=list(options)
    offset=(s["steps_left"]+n)%len(order);order=order[offset:]+order[:offset]
    return (f"@ #{n}, {54.4+ball[0]:.0f} m from our end line. The ball is {dist(ball,me):.1f} m from your centre, "
            f"height {s['ball'][2]:.1f} m. Opponent {now:.1f} m away. "
            +" | ".join(f"{k}={options[k]}" for k in order))


def main():
    frozen_json(OUT/"menu-design.json",dict(system=SYSTEM,method="On the saved first actions ask one frozen hosted "
                "Inkling checkpoint to choose the original ball, the short pass or the turn, using only observable "
                "geometry. Score the chosen simulator branch through the first goal or fifteen simulated seconds. "
                "For live testing require better net goals, "
                "no extra concessions and fewer own-half losses across the random hundred, and no increase in goals "
                "conceded in the second fifty. Known conceded cases are diagnostic."))
    items=[]
    for file in sorted((OUT/"probes").glob("seed-*.json")):
        seed=int(file.stem[5:])
        g=load_match(STUDY/("development" if seed<18865 else "confirmation")/"learned"/f"match-{seed}.json")
        for case in json.loads(file.read_text())["records"]:
            i=case["tick"];arms=case["arms"]
            original=g["decisions"][i]["reply"];move=turn(g["decisions"][i]["state"])
            assert arms["short"]["buttons"][0]=="p" and arms["turn"]["buttons"][0]==move
            items.append((case,menu(g["decisions"],i,original,move),{original:"usual","p":"short",move:"turn"}))
    assert sum(r["representative"] for r,_,_ in items)==100
    cache=DecisionCache(CACHE,"",(player("usual")/"sampler-checkpoint.txt").read_text().strip())
    def sample(item):
        r,obs,options=item;key=cache.choose(obs,SYSTEM);assert key in options
        return dict(seed=r["seed"],tick=r["tick"],key=key,option=options[key],menu=obs,case=r)
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:records=list(pool.map(sample,items))
    finally:cache.db.close()
    groups={}
    for group in ("first","second","random","known"):
        c={"original":Counter(),"inkling":Counter()};selected=Counter()
        for d in records:
            r=d["case"]
            if group=="known" and not r["diagnostic"] or group!="known" and not r["representative"]:continue
            if group in ("first","second") and (group=="first")!=(r["seed"]<18865):continue
            selected[d["option"]]+=1
            for k,mode in (("original","usual"),("inkling",d["option"])):
                a=r["arms"][mode];c[k].update(n=1,gf=a["gf"],ga=a["ga"],own_half_loss=a["own_half_loss"],outlet=a["outlet"])
        groups[group]=dict(stats=c,choices=selected)
    a,b=groups["random"]["stats"].values();second=groups["second"]["stats"]
    passed=b["gf"]-b["ga"]>a["gf"]-a["ga"] and b["ga"]<=a["ga"] and b["own_half_loss"]<a["own_half_loss"] and second["inkling"]["ga"]<=second["original"]["ga"]
    save(OUT/"menu-results.json",dict(passed=passed,groups=groups,choices=[{k:v for k,v in r.items() if k!="case"} for r in records]))
    print(passed,groups,flush=True)


if __name__=="__main__":main()
