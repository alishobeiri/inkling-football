"""Estimate which teammate will touch a completed pass first, using the visible game state."""
from math import acos, dist, exp, hypot, pi

from onside_passing import POWER
from passing_targets import held_key
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import metres


def inputs(s,k):
    head=held_key(s);ux,uy=UNIT[head];actor=s['active'];origin=metres(s['ball']);vx,vy=metres(s['ours_direction'][actor]);speed=hypot(vx,vy)
    ratings=ranked_receivers(s,head,4,54.4*POWER[k]);scores={n:(v,j) for j,(v,n,_) in enumerate(ratings)}
    rivals=[projected(s,'theirs',j,5) for j,on in enumerate(s['theirs_active']) if on]
    result=[];mask=[]
    for n in range(11):
        px,py=projected(s,'ours',n,4);dx,dy=px-origin[0],py-origin[1];length=max(.05,hypot(dx,dy));ax,ay=dx/length,dy/length
        along=ux*dx+uy*dy;side=abs(ux*dy-uy*dx);space=min(dist((px,py),p) for p in rivals)
        target=(origin[0]+54.4*POWER[k]*ux,origin[1]+54.4*POWER[k]*uy)
        near=dist((px,py),target);sx,sy=metres(s['ours_direction'][n]);rating,rank=scores.get(n,(1.,10))
        aim=max(-1,min(1,ax*ux+ay*uy));body=(vx*ax+vy*ay)/max(.08,speed)
        result.append([rating,rank/10,int(rank==0),int(rank==1),length/30,(length/30)**2,along/30,side/20,near/30,
                       aim,acos(aim)/pi,body,body*min(1,speed),ax,ay*(1 if origin[1]>0 else -1),dx/30,abs(dy)/30,
                       (px-origin[0])/30*int(actor==0),int(n==0),int(n in (1,2,3,4)),int(n in (9,10)),
                       space/10,sx*ax+sy*ay, min(2,abs(py)/20),min(1,abs(px)/50),
                       aim*min(1,abs(origin[0])/45),ax*min(1,abs(origin[0])/45)])
        mask.append(bool(s['ours_active'][n] and n!=actor))
    return result,mask


def recipients(state, button, head):
    vectors, available = inputs(state, button)
    standardized_weights = zip(head['weights'], head['mean'], head['scale'], strict=True)
    parameters = list(standardized_weights)
    scores = {n:sum(w * min(4,max(-4,(value-mean)/scale)) for value,(w,mean,scale) in zip(v,parameters,strict=True))
              for n,(v,on) in enumerate(zip(vectors,available,strict=True)) if on}
    peak=max(scores.values()); mass={n:exp(v-peak) for n,v in scores.items()}; total=sum(mass.values())
    return sorted(((v/total,n) for n,v in mass.items()),reverse=True)


def offer(rows, i, key, model):
    from pass_delivery_value import BUTTONS, NAMES, compare, eligible, routes
    from pass_release_routes import for_receiver
    if not eligible(rows,i,key):return
    s=rows[i]['state'];compare_passes=compare(routes(s),key,model)
    if not compare_passes:return
    alt,prob=compare_passes; labels={}; tops={}
    for k in (key,alt):
        likely=recipients(s,k,model['recipient_heads'][BUTTONS.index(k)])
        (_,first),(_,second)=likely[:2]; r=for_receiver(s,first,k)
        if not r:return
        if k==alt and (r['offside'] or (k=='h' and (r['gain']<5 or first==0))):return
        tops[k]=first
        labels[k]=(f"{k}={NAMES[k]}, teammate next {prob[k]['touch']:.0%}. If completed, #{first} {likely[0][0]:.0%} "
                   f"({r['gain']:+.0f} m upfield, nearest defender {r['room']:.0f} m), #{second} {likely[1][0]:.0%}. "
                   f"Own-half loss {prob[k]['loss']:.0%}, advance 8 m {prob[k]['advanced']:.0%}")
    order=[key,alt] if (s['steps_left']+s['active'])%2 else [alt,key]
    text=(f"@ #{s['active']}, {abs(metres(s['ball'])[0]):.0f} m inside our half. Score {s['score'][0]}-{s['score'][1]}. "
          'Five-second estimates at this heading. '+' | '.join(labels[k] for k in order))
    return text,dict(original=key,alternative=alt,options=order,receiver=tops[alt])
