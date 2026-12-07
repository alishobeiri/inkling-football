"""Connect a defensive first-touch pass to the next native directional decision."""
from demonstration_context import measurements
from demonstration_scout import scores,weights
from passing_targets import held_key
from player_context import ACTION_KEYS,KEY_TO_ACTION


def first_touch(rows,i):
    if i<0:
        return False
    s=rows[i]["state"];n=s["active"]
    if not n or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=-.42:
        return False
    return i==0 or rows[i-1]["state"]["possession"]!=[0,n]


def messages(game,index):
    rows=game["decisions"];s=rows[index]["state"]
    following=(index>0 and rows[index-1]["reply"]=="l" and first_touch(rows,index-1)
               and rows[index]["frame"]==rows[index-1]["frame"]+1
               and s["mode"]=="normal" and s["possession"][0]!=1 and s["active"]==rows[index-1]["state"]["active"])
    if not following and not first_touch(rows,index):
        return None
    f=measurements(s,rows[max(0,index-4):index])
    info=game["features"]["demonstration_scout"]
    ranking=scores(f,weights(info["path"],info["sha256"]))
    proposed="6" if following else "l"
    fallback=next(ACTION_KEYS[i] for i in ranking.argsort()[::-1] if ACTION_KEYS[i]!=proposed)
    if following:
        caption="Your previous button started a long pass. You still control the same defender."
        action="point straight upfield as the pass leaves"
    else:
        caption="@ has just received the ball in our defensive third."
        action="start a long ground pass upfield"
    heading=held_key(s)
    where=KEY_TO_ACTION[heading].replace("_"," ") if heading else "none"
    gap="within tackling distance" if f["nearest defender distance"]<4 else "more than four metres away"
    opts={proposed:action,fallback:KEY_TO_ACTION[fallback].replace("_"," ")}
    text=(f"{caption} Nearest opponent {gap}. Current held direction {where}. "
          +" | ".join(f"{key}={opts[key]}" for key in ACTION_KEYS if key in opts))
    return [{"role":"system","content":game["features"]["kick_direction"]["system"]},{"role":"user","content":text}]
