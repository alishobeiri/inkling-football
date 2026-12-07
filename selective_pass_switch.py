"""Request an early defender switch only when it is likely to beat the automatic handoff."""
from loose_ball_switch import useful
from pass_defender_assignment import SWITCH_SYSTEM, decision, read

def briefing(game,i):
    rows=game["decisions"]
    cfg=game["features"]["selective_pass_switch"]
    target=read(rows,i,cfg["forecast"])
    if not target or not target["switch"] or any(r.get("reply")=="w" for r in rows[max(0,i-6):i]):
        return None
    s=rows[i]["state"];kicker=rows[i-1]["state"]["possession"][1];model=cfg["delivery"]
    manual,automatic=useful(s,kicker,target["shirt"],model)
    if manual<model["cut"] or automatic>model["auto"]:return None
    cue=decision(rows,i,dict(forecast=cfg["forecast"],mode="switch_only",condition="always"))
    if cue:return cue[0],"5",cue[1]

def messages(game,i):
    cue=briefing(game,i)
    if cue:return [dict(role="system",content=SWITCH_SYSTEM),dict(role="user",content=cue[0])]
