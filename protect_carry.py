"""Offer a controlled dribble when sprinting into an oncoming tackle on either half of the pitch."""
from math import hypot

from passing_targets import held_key
from tactical_context import xy


def pressure(s):
    n=s["active"]
    p=xy(s["ours"][n])
    v=xy(s["ours_direction"][n])
    rivals=[(xy(q),xy(w)) for j,(q,w,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])) if j and on]
    def gap(t):
        return min(hypot(p[0]-x+t*(v[0]-u),p[1]-y+t*(v[1]-w))*54.4 for (x,y),(u,w) in rivals)
    return gap(0),min(gap(t) for t in (1,2,3,4,5))


def approach(rows,i):
    s=rows[i]["state"]
    n=s["active"]
    if (i<3 or not n or s["mode"]!="normal" or s["possession"]!=[0,n] or not held_key(s)
            or "sprint" not in s["sticky"] or "dribble" in s["sticky"]):
        return False
    x,y=xy(s["ball"])
    if x*54.4>37.9 and abs(y)*54.4<20.16:
        return False
    if hypot(*xy(s["ours_direction"][n]))*54.4<.25:
        return False
    for old in rows[i-3:i]:
        z=old["state"]
        if z["active"]!=n or z["mode"]!="normal" or z["possession"]!=[0,n] or z["score"]!=s["score"] or old["reply"] in ("s","p","h","l","R"):
            return False
    now,near=pressure(s)
    return 2.5<=now<=7 and near<=2.5 and now-near>=1


def stage(rows,i,mode):
    s=rows[i]["state"]
    if mode=="bounded" and "dribble" in s["sticky"]:
        for j in range(i-1,max(-1,i-5),-1):
            first=rows[j]
            if first["reply"]!="d" or first["state"]["active"]!=s["active"]:
                continue
            if (s["mode"]=="normal" and s["possession"]==[0,s["active"]] and s["score"]==first["state"]["score"]
                    and "sprint" not in s["sticky"] and pressure(s)[0]<=5):
                return "5","Close dribble is active while the defender challenges."
            break
        return "D","Close dribble is still held after the brief touch."
    # The first button is a release. Carry the two-step instruction only as long as it is relevant.
    if "sprint" not in s["sticky"]:
        for j in range(i-1,max(-1,i-13),-1):
            r=rows[j]
            if r["reply"]=="r":
                break
            if r["reply"]!="R" or not approach(rows,j):
                continue
            same=(s["score"]==r["state"]["score"] and s["mode"]=="normal" and
                  all(z["state"]["possession"]==r["state"]["possession"] and z["state"]["active"]==r["state"]["active"]
                      for z in rows[j:i+1]))
            gap=pressure(s)[0] if same else 100
            if "dribble" in s["sticky"]:
                if not same or gap>5 or i-j>=7:
                    return "D","The challenge has ended. Release close dribble."
                return "5","Close dribble is active while the defender challenges."
            tried=any(z["reply"]=="d" for z in rows[j+1:i])
            if mode in ("control","bounded") and not tried and i-j<=3 and same and gap<=5:
                return "d","Sprint is off and the defender is still close. Start close dribble."
            if not same or gap>5 or i-j>=7 or tried:
                return "r","The close-control phase is over. Sprint is available again."
            return None
    if approach(rows,i):
        return "R","At sprint speed your paths bring the opponent within tackling distance in half a second."


def messages(game,i):
    from phase_controls import keys_for,options
    from player_context import messages_at
    from sampling_protocol import displayed_keys
    fs=game["features"]
    cue=stage(game["decisions"],i,fs["protect_carry"]["mode"])
    if not cue:
        return None
    key,info=cue
    if fs["protect_carry"]["mode"]=="bounded" and key=="D":
        return [dict(role="system",content=fs["protect_carry"]["system"]),dict(role="user",content=info+
                     " D=finish the touch and switch close dribble off now | 5=keep close dribble held for another tick")]
    usual=fs.copy()
    del usual["protect_carry"]
    controls=keys_for(*options(usual))
    base=messages_at(dict(game,features=usual),i)[1]["content"]
    choices={k:v.replace("_"," ") for k,v in displayed_keys(base,controls).items()}
    if key=="5" and "r" in choices:
        del choices["r"]
        choices["D"]="release dribble"
    desc={"R":"release sprint for a shorter touch","d":"engage close dribble with sprint off",
          "5":"keep close dribbling","D":"release dribble","r":"resume sprint"}
    choices[key]=desc[key]
    return [dict(role="system",content=fs["protect_carry"]["system"]),dict(role="user",content=info+" "+
                 " | ".join(f"{k}={v}" for k,v in choices.items()))]
