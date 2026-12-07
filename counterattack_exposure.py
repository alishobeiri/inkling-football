"""Read the covering line at a possible interception, using only the visible state."""
from math import dist, exp, hypot

from first_touch_danger import log_odds
from short_pass_projection import projected
from shot_preparation import metres


def cover(state, point, ticks=0):
    x,y=point
    length=max(1.,hypot(x+54.4,y))
    ux,uy=(-54.4-x)/length,-y/length
    defenders=[(n,projected(state,'ours',n,min(ticks,5))) for n,on in enumerate(state['ours_active']) if n and on]
    between=[]
    for shirt,(dx,dy) in defenders:
        forward=(dx-x)*ux+(dy-y)*uy
        if 0<forward<length:
            lateral=abs((dx-x)*uy-(dy-y)*ux)
            between.append((lateral,forward,shirt))
    run=min(10.,length*.55)
    aim=(x+run*ux,y+run*uy)
    arrival,blocker=min((dist(p,aim),n) for n,p in defenders)
    keeper=projected(state,'ours',0,min(ticks,3))
    nearest=min(dist(p,point) for _,p in defenders)
    narrow=sum(d<6 for d,_,_ in between)
    supporting=sum(1 for n,on in enumerate(state['theirs_active']) if n and on and
                   (projected(state,'theirs',n,min(ticks,5))[0]-x)*ux+
                   (projected(state,'theirs',n,min(ticks,5))[1]-y)*uy>2 and
                   dist(projected(state,'theirs',n,min(ticks,5)),point)<22)
    depth=max(0,x+54.4)
    location=[depth/54.4,abs(y)/35,length/55,max(0,22-depth)/22]
    geometry=[len(between)/10,narrow/5,min(25,min((v[0] for v in between),default=25))/10,
              min(35,arrival)/10,(arrival-run)/10,min(25,nearest)/10,dist(keeper,(-54.4,0))/10,
              supporting/5,(not narrow)*max(0,35-depth)/35]
    return dict(location=location,geometry=geometry,depth=depth,width=abs(y),narrow=narrow,
                between=len(between),blocker=blocker,arrival_minus_runner=arrival-run)


def threat(facts,model):
    vector=facts['location']+(facts['geometry'] if model['geometry'] else [])
    return [1/(1+exp(-max(-30,min(30,log_odds(vector,head))))) for head in model['heads']]


def pass_interception(state,key,route):
    start=metres(state['ball'])
    end=projected(state,'ours',route['shirt'],4)
    travel=min(20,dist(start,end)/(1.6 if key=='p' else 2.3))
    rivals=[n for n,on in enumerate(state['theirs_active']) if on]
    closest=None
    for fraction in (.15,.35,.55,.75,.95):
        when=2+fraction*travel
        point=tuple(a+fraction*(b-a) for a,b in zip(start,end))
        gap,shirt=min((dist(projected(state,'theirs',n,when),point),n) for n in rivals)
        if closest is None or gap<closest[0]:closest=(gap,shirt,point,when)
    gap,shirt,point,when=closest
    return dict(rival=shirt,gap=gap,point=point,ticks=when,facts=cover(state,point,when))
