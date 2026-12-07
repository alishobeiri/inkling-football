"""Count how open-play possessions end, including opponent recoveries following a shot request."""
from collections import Counter
from itertools import chain

KICK_KEYS={"shot":"s","short_pass":"p","long_pass":"l","high_pass":"h"}


def endings(game):
    c=Counter(possessions=0,giveaways=0,after_shot=0,own_half=0,opposing_half=0,stoppages=0,
              goal_for=0,goal_against=0,unfinished=0,box_visits=0,goals_after_giveaway=0)
    last=None
    kick=None
    owned_ticks=0
    carrier_controlled=False
    entered=False
    previous_score=None
    scoring_loss=False
    for i,row in enumerate(chain(game["decisions"],(dict(state=game["final_state"]),))):
        s=row["state"]
        side,n=s["possession"]
        changed=previous_score is not None and previous_score!=s["score"]
        if changed or s["mode"]!="normal":
            if changed and scoring_loss and s["score"][1]>previous_score[1]:
                c["goals_after_giveaway"]+=1
            if last is not None:
                reason="goal_for" if changed and s["score"][0]>previous_score[0] else "goal_against" if changed else "stoppages"
                c[reason]+=1
            last=kick=None
            entered=scoring_loss=False
        previous_score=s["score"]
        if s["mode"]!="normal":
            continue
        if side==0:
            # A keeper can register a touch after a shot has already crossed our goal line.
            behind_line=n==0 and s["ball"][0]<-1
            if not behind_line:
                scoring_loss=False
            if last is None:
                c["possessions"]+=1
                owned_ticks=0
            owned_ticks+=1
            if last is None or last[1]!=n or last[0]!=i-1:
                kick=None
                carrier_controlled=False
            carrier_controlled|=s["active"]==n
            if s["active"]==n and row.get("action") in KICK_KEYS:
                kick=(i,KICK_KEYS[row["action"]])
            if not entered and s["ball"][0]*54.4>=37.9 and abs(s["ball"][1])*83.6<=20.16:
                c["box_visits"]+=1
                entered=True
            last=(i,n,s["ball"][0],s)
        elif side==1 and last is not None:
            key=kick[1] if kick is not None and last[0]-kick[0]<=12 else None
            after_shot=key=="s"
            if after_shot:
                c["after_shot"]+=1
            else:
                c["giveaways"]+=1
                c["own_half" if last[2]<0 else "opposing_half"]+=1
                if last[2]<0:
                    position=last[3]
                    support=sum(on and j not in (0,last[1]) and p[0]<last[2]
                                for j,(on,p) in enumerate(zip(position["ours_active"],position["ours"])))
                    c["own_half_limited_cover" if support<=1 else "own_half_supported"]+=1
                category={"p":"short_pass_input","l":"long_pass_input","h":"high_pass_input"}.get(key)
                c[category or ("no_recent_kick" if carrier_controlled else "carrier_never_controlled")]+=1
                c["lost_within_two_owned_ticks"]+=owned_ticks<=2
            scoring_loss=not after_shot
            last=kick=None
            entered=False
    c["unfinished"]=int(last is not None)
    assert c["giveaways"]==c["own_half"]+c["opposing_half"]
    assert c["own_half"]==c["own_half_limited_cover"]+c["own_half_supported"]
    assert c["giveaways"]==sum(c[k] for k in ("short_pass_input","long_pass_input","high_pass_input","no_recent_kick","carrier_never_controlled"))
    assert c["possessions"]==sum(c[k] for k in ("giveaways","after_shot","stoppages","goal_for","goal_against","unfinished"))
    return c


def rates(c):
    n=c["possessions"]
    return {k:round(100*c[k]/n,2) if n else None for k in ("giveaways","own_half","opposing_half","after_shot",
             "stoppages","box_visits")}


def expected_turnover_cost(c,probabilities):
    """Expected goals on the next opposing possession across this set of non-shot giveaways."""
    return (c["own_half_limited_cover"]*probabilities["non-shot in own half with limited cover"]
            +c["own_half_supported"]*probabilities["non-shot in own half with support"]
            +c["opposing_half"]*probabilities["non-shot in opposing half"])
