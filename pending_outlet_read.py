"""Describe a competing pass request before Inkling calls for a different kick."""
from math import dist

from outlet_windup import windup
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres

SYSTEM=("You control @ and attack right. A previous pass may already be winding up. "
        "Changing the aim can steer it at contact. A different kick request may arrive too late. "
        "Read the projected receivers for the pass that could actually leave the boot. "
        "Keep possession or advance safely. Choose one displayed button."+MENU_SUFFIX)


def existing_request(rows,index):
    state=rows[index]["state"]
    n=state["active"]
    for j in range(index-1,max(-1,index-9),-1):
        old=rows[j];s=old["state"]
        if s["active"]!=n or s["possession"]!=[0,n] or s["score"]!=state["score"] or s["mode"]!="normal":
            break
        if old["reply"] in ("p","l","h","s"):
            if windup([r["state"] for r in rows[j:index+1]],n):
                return dict(button=old["reply"],age=index-j)
            break


def receiver(estimate):
    if not estimate:return "uncertain receiver"
    risk=", offside risk" if estimate["offside"] else ""
    return (f"#{estimate['shirt']}, {estimate['gain']:+.0f} m upfield, "
            f"{estimate['room']:.1f} m of space, {estimate['lane']:.1f} m lane clearance{risk}")


def offer(rows,index,original,_=None):
    row=rows[index]
    if original!="h" or not row.get("forward_pass_value"):return
    prior=existing_request(rows,index)
    if not prior or prior["button"] not in ("p","l"):return
    s=row["state"];head=held_key(s)
    if head not in ("6","9","3"):return
    left=route(s,"6",prior["button"]);held=route(s,head,prior["button"]);high=route(s,head,"h")
    if not left or not held or not high:return
    ground=KEY_TO_ACTION[prior["button"]].replace("_"," ")
    n=s["active"]
    gap=dist(metres(s["ball"]),metres(s["ours"][n]))
    text=(f"@ #{n} in our half, score {s['score'][0]}-{s['score'][1]}. You requested a {ground} "
          f"{prior['age']/10:.1f} s ago. Ball {gap:.1f} m away with no clear release. "
          f"If a loft releases on this heading, possible receiver {receiver(high)}. ")
    options=[f"6=aim straight upfield for the pending {ground} toward {receiver(left)}",
             f"h=request the loft on the held heading. If the earlier {ground} releases it points toward {receiver(held)}"]
    if (n+s["steps_left"])%2:options.reverse()
    return text+" | ".join(options),dict(original=original,options=["h","6"],prior=prior,receiver=held["shirt"],
                                         straight_receiver=left["shirt"],loft_receiver=high["shirt"],heading=head)


def messages(game,index):
    from outlet_pass_intent import pair
    rows=game["decisions"]
    saved=rows[index]["pending_outlet_context"]
    text,tag=offer(rows,index,saved["original"])
    assert saved==tag
    return pair(game["features"]["pending_outlet_context"]["system"],text)


def decide(game,index,choose):
    from lead_contact_policy import decide as usual
    from outlet_pass_intent import pair
    features=game["features"].copy()
    instruction=features.pop("pending_outlet_context")["system"]
    key=usual(dict(game,features=features),index,choose)
    if update:=offer(game["decisions"],index,key):
        text,tag=update
        game["decisions"][index]["pending_outlet_context"]=tag
        return choose(pair(instruction,text))
    return key
