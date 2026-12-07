"""Leave the first receiver to the nearer teammate and protect against the next pass."""
from math import dist, hypot
from tactical_context import direction,lane_gap,xy
M=54.4
def select(s,info,kicker,keep=None):
    primary=info["receiver"];partner=info["shirt"];n=s["active"]
    if not n or n==partner:return None
    ball=info["dest"];t=min(7,info["eta"])
    def where(team,j):
        x,y=xy(s[team][j]);u,v=xy(s[team+"_direction"][j]);return (x+t*u,y+t*v)
    line=min(0,ball[0],sorted(where("ours",j)[0] for j,on in enumerate(s["ours_active"]) if on)[1])
    me=where("ours",n)
    defenders=[where("ours",j) for j,on in enumerate(s["ours_active"]) if on and j not in (0,n,partner)]
    possible=[]
    for j,on in enumerate(s["theirs_active"]):
        if not on or j in (0,primary):continue
        if keep is not None and j!=keep:continue
        q=where("theirs",j);depth=(1+q[0])*M;width=abs(q[1])*M
        length=dist(ball,q)*M
        if not 2<depth<33 or width>19 or not 4<length<28 or q[0]<line-.025:continue
        gap=dist(q,me)*M
        support=min(dist(q,d)*M for d in defenders)
        if gap>18 or support<gap-2 or support<2.3:continue
        lane=lane_gap(ball,q,defenders)*M
        if lane<1.4:continue
        threat= -.30*depth-.22*width-.37*gap+.20*min(support,12)+.20*min(lane,7)+(j==kicker)
        possible.append((threat,j))
    return max(possible)[1] if possible else None

def move(s,info,kicker,mode,keep):
    j=select(s,info,kicker,keep)
    if j is None:return None
    n=s["active"];r=xy(s["theirs"][j]);rv=xy(s["theirs_direction"][j])
    q=(r[0]+4*rv[0],r[1]+4*rv[1]);b=info["dest"]
    if s["possession"]==[1,info["receiver"]]:b=xy(s["ball"])
    if mode=="screen_second":target_from=b
    elif mode=="mark_second":target_from=(-1,0)
    else:raise ValueError(mode)
    distance=max(.01,dist(q,target_from))
    target=tuple(x+.044*(a-x)/distance for x,a in zip(q,target_from))
    me=xy(s["ours"][n]);v=xy(s["ours_direction"][n]);projection=(me[0]+2*v[0],me[1]+2*v[1])
    key="x" if dist(projection,target)*M<1.05 else direction(target,projection)
    if key=="5":return None
    action="screen the next pass" if mode=="screen_second" else "run goal-side with the second runner"
    return (f"Teammate #{info['shirt']} is nearer to their likely receiver #{info['receiver']}. "
            f"The next open option is their #{j}. {key}={action} | 5=keep the current heading",(key,"5"))
