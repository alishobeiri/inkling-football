"""Count controlled visits to our half and the outcome when the ball leaves that spell."""
from collections import Counter
from itertools import chain


def own_half_outcomes(game):
    active=False
    previous=None
    counts=Counter(visits=0,controlled_exits=0,turnovers=0,stoppages=0,goals_for=0,goals_against=0,unfinished=0)
    for r in chain(game["decisions"],(dict(state=game["final_state"]),)):
        s=r["state"]
        if active and previous is not None and previous!=s["score"]:
            counts["goals_for" if s["score"][0]>previous[0] else "goals_against"]+=1
            active=False
        previous=s["score"]
        if s["mode"]!="normal":
            if active:
                counts["stoppages"]+=1
                active=False
            continue
        team,_=s["possession"]
        if team==0:
            if s["ball"][0]<0 and not active:
                counts["visits"]+=1
                active=True
            elif s["ball"][0]>=0 and active:
                counts["controlled_exits"]+=1
                active=False
        elif team==1 and active:
            counts["turnovers"]+=1
            active=False
    counts["unfinished"]=int(active)
    assert counts["visits"]==sum(v for k,v in counts.items() if k!="visits")
    return dict(counts)
