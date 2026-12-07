"""Show the two routes into a moving-ball duel and retain Inkling's chosen route for that flight."""
from math import dist

from concession_risk import messages as ranked
from opponent_receiver import weights
from player_context import KEY_TO_ACTION
from running_ball import ball_at,briefing as route,encode,launch,predictions
from tactical_context import xy

GUIDE=("You defend the left goal. @ marks your current player. Their runner is chasing a low forward "
       "pass. Compare our normal route with stepping into the ball's path or covering the receiver. "
       "The distance forecast can be wrong. Decide from the race and our remaining cover. "
       "Your reply is one displayed native button.")


def opening(game,i):
    rows=game["decisions"]
    stamp=launch(rows,i)
    if stamp is None:
        return None
    cfg=game["features"]["race_decision"]
    plans={m:dict(game,features=dict(game["features"],running_ball=dict(cfg["forecast"],approach=m)))
           for m in ("meet","screen")}
    for j in range(stamp[0],i+1):
        menus={m:route(g,j) for m,g in plans.items()}
        if not any(menus.values()):continue
        s=rows[j]["state"];n=s["active"];model=cfg["forecast"]
        native_rank=ranked(game,j)[-1]["content"]
        preferred=native_rank.split("preference is ")[1][0]
        second=native_rank.split("Alternative ")[1][0]
        lookup={preferred:"original"}
        for m,cue in menus.items():
            if cue and cue[1][1] not in lookup:
                lookup[cue[1][1]]=m
        if j!=i:
            approach=lookup.get(rows[j].get("reply"),"original")
            if approach=="original":return None
            follow=route(plans[approach],i)
            if not follow:return None
            return model["system"],follow[0],None
        x,mask=encode(s,j-stamp[0],stamp[1]);p,times=predictions(x,mask,weights(model["path"],model["sha256"]))
        k=int(p.argmax());t=float(times[k]);point=ball_at(s,t)
        ppos=xy(s["ours"][n]);gap=dist(ppos,point)*54.4
        support=min(dist(xy(pos),point)*54.4 for num,pos in enumerate(s["ours"]) if num!=n and s["ours_active"][num])
        margin=.78*t+1.8-gap
        race="a step early" if margin>=1.5 else "at about the same time" if margin>=-1.5 else "a step late"
        cover="another teammate is within 5 m of the touch" if support<5 else "another teammate is within 10 m" if support<10 else "the next teammate is over 10 m away"
        position="goal-side of the projected touch" if ppos[0]<=point[0] else "upfield of the projected touch"
        phase="near our penalty area" if point[0]<-.52 else "in midfield"
        confidence="strong" if "clear preference" in native_rank else "narrow"
        labels={"original":"follow our usual route","meet":"meet the pass","screen":"cover the next touch from inside"}
        menu=[]
        for key,m in sorted(lookup.items()):
            agreement=" (also ranked second)" if key==second else ""
            menu.append(f"{key}={KEY_TO_ACTION[key].replace('_',' ')} to {labels[m]}{agreement}")
        text=(f"Their pass is {phase}. @ is {position}. You project to arrive {race}, and {cover}. "
              f"Our usual preference is {confidence}. "+" | ".join(menu))
        return cfg["system"],text,lookup
    return None


def messages(game,i):
    menu=opening(game,i)
    if menu:
        return [dict(role="system",content=menu[0]),dict(role="user",content=menu[1])]
