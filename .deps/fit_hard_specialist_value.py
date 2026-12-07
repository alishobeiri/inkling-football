"""Learn where the trained checkpoint improves on Inkling's original defensive reply."""
import json

from dotenv import load_dotenv
import numpy as np
import tinker
from tml_renderers import renderers

from collect_hard_defense_rl import OUT,files
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from defense_specialist_value import expected_gain,features
from match_store import load_match,save
from train_hard_defense_rl import ADAPTER,datum,batch_lp

DEST=OUT/"specialist-value"


def main():
    DEST.mkdir(exist_ok=True)
    frozen_json(DEST/"design.json",dict(method="Predict the return difference between the trained specialist's legal "
        "greedy action and the archived original using information available before either alternate is played. "
        "Fit a ridge with penalty 80 on the existing training fixtures, equal weighting by fixture. Ask the "
        "specialist only for positive predicted return. Require higher held-out replay reward than both always "
        "asking and the archived actions, and no more conceded goals than either, before a full-match test."))
    load_dotenv(ROOT/".env")
    client=tinker.ServiceClient().create_training_client_from_state((ADAPTER/"training-checkpoint.txt").read_text().strip()).result()
    renderer=renderers.Inkling2(effort=0.)
    scores={};model=None
    for group,paths in files().items():
        rows=[];states=[];starts=[]
        for p in paths:
            rs=json.loads((OUT/group/p.name).read_text());game=load_match(p)
            rows.extend(rs);states.extend(game["decisions"][r["tick"]]["state"] for r in rs)
            starts.extend([1/len(rs)]*len(rs) if rs else [])
        items=[datum(renderer,r) for r in rows]
        lp=batch_lp(client,items)
        proposals=[list(r["outcomes"])[int(l.argmax())] for r,l in zip(rows,lp,strict=True)]
        if group=="train":
            x=np.asarray([features(s,r["usual"]) for r,s in zip(rows,states,strict=True)])
            y=np.asarray([r["outcomes"][k]["reward"]-r["outcomes"][r["usual"]]["reward"] for k,r in zip(proposals,rows,strict=True)])
            weights=np.asarray(starts);weights/=weights.mean()
            mu=x.mean(0);scale=np.maximum(x.std(0),.1);z=np.clip((x-mu)/scale,-3,3)
            center=np.average(z,axis=0,weights=weights);bias=np.average(y,weights=weights);a=z-center
            coef=np.linalg.solve(a.T@(weights[:,None]*a)+80*np.eye(x.shape[1]),a.T@(weights*(y-bias)))
            model=dict(weights=coef.tolist(),mean=mu.tolist(),scale=scale.tolist(),bias=float(bias-center@coef))
            save(DEST/"model.json",model)
        tallies={m:dict(n=0,changed=0,reward=0,gf=0,ga=0,secure=0) for m in ("original","trained","selective")}
        for r,s,k in zip(rows,states,proposals,strict=True):
            original=r["usual"];ask=expected_gain(s,original,model)>0
            for mode,act in (("original",original),("trained",k),("selective",k if ask else original)):
                t=tallies[mode];a=r["outcomes"][act];t["n"]+=1;t["changed"]+=act!=original
                for v in ("reward","gf","ga","secure"):t[v]+=a[v]
        scores[group]=tallies
        save(DEST/(group+".json"),tallies);print(group,tallies,flush=True)
    d=scores["validation"];m=d["selective"]
    passed=all(m["reward"]>d[k]["reward"] and m["ga"]<=d[k]["ga"] for k in ("original","trained"))
    save(DEST/"decision.json",dict(passed=passed))


if __name__=="__main__":main()
