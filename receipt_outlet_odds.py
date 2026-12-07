"""Put calibrated, action-specific outcomes next to the runner's options."""
from math import exp

from hard_first_touch import LABELS
from receipt_outlet import read
from sampling_protocol import displayed_keys


def probability(x,model):
    z=[max(-3,min(3,(v-m)/d)) for v,m,d in zip(x,model["mean"],model["scale"],strict=True)]
    score=model["bias"]+sum(w*v for w,v in zip(model["weights"],z,strict=True))
    return 1/(1+exp(-max(-30,min(30,score))))


def describe(x,heads):
    def percent(mode,event):
        return str(round(10*probability(x,heads[mode+"/"+event]))*10)+"%"
    pieces=[]
    for mode,label in (("usual","current action"),("pass","short pass")):
        values=[]
        for event,title in (("own_half_loss","own-half loss"),("outlet","teammate reaches ball"),("progress","8 m advance")):
            if mode+"/"+event in heads:values.append(title+" "+percent(mode,event))
        if values:pieces.append("With the "+label+", "+", ".join(values))
    text="Estimates from similar first touches over 3 s. "+". ".join(pieces)+". " if pieces else ""
    if "pass/short" in heads:
        text+="Chance of a ground kick from the passer within 1.5 s is "+percent("pass","short")+". "
    return text


def augment(rows,i,key,text,heads):
    x=read(rows,i,key)["x"]
    first=next(iter(displayed_keys(text,LABELS)))
    index=text.index(first+"=")
    return text[:index]+describe(x,heads)+text[index:]
