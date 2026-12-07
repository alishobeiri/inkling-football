"""Separate slowing the carrier from the timing of the subsequent outlet pass."""
from circulation import anchor,briefing as draw_briefing,route
from passing_targets import held_key


def briefing(game,i):
    cfg=game["features"]["circulation_timing"]
    rows=game["decisions"]
    j=anchor(rows,i)
    if j is None:
        return None
    if j==i:
        features=game["features"].copy()
        del features["circulation_timing"]
        features["circulation"]=dict(cfg,mode="draw")
        return draw_briefing(dict(game,features=features),i)
    if cfg["mode"]=="coast" or i-j>7:
        return None
    start=rows[j]["state"]
    key="R" if "sprint" in start["sticky"] else "x" if held_key(start) else "5"
    if rows[j]["reply"]!=key or not route(start):
        return None
    plan=route(rows[j+1]["state"])
    if not plan:
        return None
    shirt,_,aim=plan
    if i==j+1:
        return ("Pace reduced. p=release the short pass | 6=carry forward",("p","6"),
                dict(phase="release",key="p",target=shirt))
    if rows[j+1]["reply"]!="p":
        return None
    for t in range(j+2,i+1):
        expect="5" if held_key(rows[t]["state"])==aim else aim
        if t==i:
            if expect=="5":
                return "The outlet is lined up. 5=keep the aim | x=release direction",("5","x"),dict(phase="follow",key="5",target=shirt)
            return f"Short pass started. {aim}=aim at the outlet | 5=keep current aim",(aim,"5"),dict(phase="aim",key=aim,target=shirt)
        if rows[t]["reply"]!=expect:
            return None


def messages(game,i):
    if cue:=briefing(game,i):
        return [dict(role="system",content=game["features"]["circulation_timing"]["system"]),
                dict(role="user",content=cue[0])]
