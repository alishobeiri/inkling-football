"""Keep defensive assignments briefly and use the whole attack when Inkling needs a goal."""
from concession_risk import features,predict,messages as risk_messages
from demonstration_scout import weights
from spatial_scout import messages as spatial


def messages(game,index):
    fs=game["features"];cfg=fs["match_shape"];risk=fs["concession_risk"]
    rows=game["decisions"];s=rows[index]["state"];us,them=s["score"]
    attacking=(cfg["attack"] and us<=them and s["mode"]=="normal" and s["active"]!=0
               and s["possession"]==[0,s["active"]] and s["ball"][0]>.12)
    if cfg.get("only_after_conceding"):
        attacking &= them>0
    stay=False
    if cfg["persist"] and us>them and them==0:
        now=features(s)
        if now is not None and s["ball"][0]<0:
            model=weights(risk["path"],risk["sha256"])
            threshold=risk["threshold"];p=predict(now,model)
            if .5*threshold<=p<threshold:
                for row in reversed(rows[max(0,index-6):index]):
                    old=row["state"]
                    if old["score"]!=s["score"] or old["mode"]!="normal" or old["possession"][0]==0:
                        break
                    x=features(old)
                    if x is not None and predict(x,model)>=threshold:
                        stay=True
                        break
    if not (attacking or stay):
        return risk_messages(game,index)
    expanded=dict(fs,spatial_scout=dict(**risk["spatial"],scope="all",weight=1.))
    return spatial(dict(game,features=expanded),index)
