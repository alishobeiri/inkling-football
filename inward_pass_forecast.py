"""Estimate an imminent inward pass and its recipient from the winger's last few touches."""
import numpy as np

from opponent_receiver import encode,probabilities,weights


def inputs(rows,index):
    s=rows[index]["state"]
    x,mask=encode(s)
    same=[s]
    for row in reversed(rows[max(0,index-8):index]):
        old=row["state"]
        if old["possession"]!=s["possession"] or old["mode"]!=s["mode"] or old["score"]!=s["score"]:break
        same.append(old)
    pos=np.asarray(s["theirs"]+[s["ball"][:2]],dtype=np.float32)
    sign=1 if s["ball"][1]>=0 else -1
    scale=np.array([54.4,sign*83.6],dtype=np.float32)
    extra=[]
    for delay in (2,6):
        then=same[min(delay,len(same)-1)]
        old=np.asarray(then["theirs"]+[then["ball"][:2]],dtype=np.float32)
        changes=(pos-old)*scale
        extra.extend([changes,np.broadcast_to(changes[-1],changes.shape)])
    extra.append(np.full((len(x),1),len(same)-1,dtype=np.float32))
    return np.column_stack((x,*extra)),mask


def prediction(rows,index,model):
    x,mask=inputs(rows,index)
    return probabilities(x,mask,weights(model["path"],model["sha256"]))
