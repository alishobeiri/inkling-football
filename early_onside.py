"""Show the legal passing window for a runner approaching the offside line."""
from math import dist
from moving_offside import projection
from offside_attempt import initial_request
from onside_passing import POWER, margin
from passing_targets import held_key,receivers,receiver_on_heading
from phase_controls import keys_for,options
from sampling_protocol import MENU_SUFFIX,displayed_keys
from tactical_context import lane_gap,xy

SYSTEM=("You control @ and attack right. A teammate must be onside when your foot plays the pass. "
        "A runner who starts onside can receive beyond the defensive line. Time the ground pass "
        "while the lane is open. Choose one displayed button."+MENU_SUFFIX)

def window(game,i):
    rows=game["decisions"];s=rows[i]["state"];n=s["active"];head=held_key(s)
    if (not n or head not in ("6","9","3") or not -.30<s["ball"][0]<.80
            or not initial_request(rows,i)):return None
    pitch=receivers(s,rows[i-1]["state"] if i else None)
    runner,rx,ry=receiver_on_heading(*pitch,head,POWER["p"])
    begin=xy(s["ours"][n]);end=(rx,ry);length=dist(begin,end)*54.4
    if not runner or rx-begin[0]<.07 or not 5<length<29:return None
    now=margin(s,runner);soon=projection(s,runner,6);late=projection(s,runner,16)
    if not (-10<now<=-1.5 and soon<=-.6 and late>=-.6 and late-soon>1.4):return None
    rivals=[xy(p) for p,a in zip(s["theirs"],s["theirs_active"]) if a]
    if min(dist(end,p) for p in rivals)*54.4<2.5 or lane_gap(begin,end,rivals)*54.4<1.6:return None
    return runner,now,soon,late

def briefing(game,i):
    hit=window(game,i)
    if not hit:return None
    from player_context import messages_at
    fs=game["features"].copy();fs.pop("early_onside",None)
    normal=messages_at(dict(game,features=fs),i)[1]["content"]
    keys=displayed_keys(normal,keys_for(*options(fs)))
    if "s" in keys:return None
    usual=normal.split("preference is ",1)[1][0] if "preference is " in normal else next(iter(keys))
    runner,now,soon,late=hit
    labels={k:v.replace("_"," ") for k,v in keys.items() if k not in POWER}
    labels["p"]=f"play the ground pass toward running #{runner} now"
    labels.setdefault("5","continue carrying")
    text=f"#{runner} is onside with {round(-now)} m to spare. The passing lane is open and that gap is closing. "
    return text+" | ".join(f"{k}={v}" for k,v in labels.items()),usual,tuple(labels)

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=game["features"]["early_onside"]["system"]),dict(role="user",content=cue[0])]
