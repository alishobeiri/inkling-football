"""Offer an additional native heading only when it improves both projected defensive distances."""
from math import dist

from defensive_demonstration_context import offer
from delivery_approach import displacement
from lead_reception import ahead,unit
from player_context import KEY_TO_ACTION
from short_pass_projection import UNIT,projected
from shot_preparation import metres


def menus(game,tick,ordinary):
    base=offer(game,tick,ordinary)
    if not base:
        return
    system,old,live,tag=base
    s=game['decisions'][tick]['state'];me=metres(s['ours'][s['active']])
    model=game['features']['defend_wide_delivery']['approach_model']
    options=tag['options']
    candidates=list(dict.fromkeys([*options,*UNIT]))
    projection={}
    improvements={}
    for ticks in (3,6):
        touch=projected(s,'theirs',tag['carrier'],ticks)
        to_goal=unit(-54.4-touch[0],-touch[1])
        block=ahead(touch,to_goal,min(3.5,.5*dist(touch,(-54.4,0.))))
        distances={}
        for k in candidates:
            movement=displacement(s,k,ticks,model)
            if movement is not None:
                end=ahead(me,movement,1)
                distances[k]=(dist(end,touch),dist(end,block))
        if any(k not in distances for k in options):
            return
        best=[min(distances[k][j] for k in options) for j in (0,1)]
        improvements[ticks]={k:min(best[j]-v[j] for j in (0,1)) for k,v in distances.items() if k not in options}
        projection[ticks]=distances
    valid=[k for k,gain in improvements[6].items() if gain>=1 and improvements[3][k]>=0]
    if not valid:
        return
    extra=max(valid,key=lambda k:improvements[6][k])
    intro=live.removesuffix(old)
    intro+=('For each heading held 0.6 s, estimated metres to the carrier and to the point '
            'up to 3.5 m between him and our goal. Smaller is closer. ')
    def label(k,reason):
        a,b=projection[6][k]
        name=KEY_TO_ACTION[k].replace('_',' ')
        return f'{k}={name}, {reason}, {a:.1f} m to carrier and {b:.1f} m to cover'
    first,second=options
    text=intro+label(first,tag['strength']+' demonstration preference')+' | '+label(second,'demonstration alternative')
    expanded=text+' | '+label(extra,'other available heading')
    return system,text,expanded,dict(tag,options=[*options,extra],extra=extra,
        gain_at_06s=round(improvements[6][extra],2),gain_at_03s=round(improvements[3][extra],2))
