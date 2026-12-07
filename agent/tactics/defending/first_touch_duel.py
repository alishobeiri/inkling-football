"""Find the first moment a nearby opponent receives the ball in our defensive half."""
from math import dist

from tactical_context import xy


def receiving(rows,i):
    s=rows[i]["state"]
    side,shirt=s["possession"]
    n=s["active"]
    if not i or s["mode"]!="normal" or side!=1 or not shirt or not n or s["ball"][2]>1.35:
        return None
    b=xy(s["ball"])
    if not 0<(1+b[0])*54.4<=48 or abs(b[1])*54.4>26:
        return None
    gap=dist(xy(s["ours"][n]),b)*54.4
    if gap>3.25:
        return None
    source="loose"
    for j in range(i-1,max(-1,i-44),-1):
        z=rows[j]["state"]
        if z["mode"]!="normal" or z["score"]!=s["score"]:
            source="restart"
            break
        who,k=z["possession"]
        if who!=-1:
            if who==1 and k==shirt:
                return None
            source="their pass" if who==1 else "turnover"
            break
    return dict(shirt=shirt,active=n,gap=round(gap,2),depth=round((1+b[0])*54.4,2),
                source=source,behind=s["ours"][n][0]>s["theirs"][shirt][0])
