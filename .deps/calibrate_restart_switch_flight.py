"""Check the prospective accuracy of the landing estimate at the instant of the kick."""
from concurrent.futures import ProcessPoolExecutor
from math import dist
from random import Random
import json
import numpy as np

from compare_clean_defenses import frozen_json
from fit_counterattack_actions import OUT as PRIOR
from match_store import load_match,save
from restart_flight import flight_features,parameters
from restart_switch_choice import release
from shot_preparation import metres
from test_cover_behind_keeper import archives

OUT=PRIOR/"free-kick-audit/hosted-restart"


def extract(path):
    g=load_match(path);rows=g["decisions"];events=[]
    for i in range(1,len(rows)-40):
        if not release(rows,i):
            continue
        s=rows[i]["state"];b=metres(s["ball"]);v=metres(s["ball_direction"])
        j=next((j for j in range(i+1,i+41) if rows[j]["state"]["mode"]!="normal" or
                rows[j]["state"]["score"]!=s["score"] or rows[j]["state"]["possession"][0]>=0),None)
        if j is None or rows[j]["state"]["mode"]!="normal" or rows[j]["state"]["score"]!=s["score"]:
            continue
        end=metres(rows[j]["state"]["ball"])
        _,_,x=flight_features(rows,i,i-1)
        events.append((x,[end[k]-b[k] for k in (0,1)],[10*v[0],10*v[1]]))
    return events


def validation(data,model):
    errors=[]
    for x,y,short in data:
        if model["name"]=="one_second":p=short
        elif model["name"]=="physics":p=x[1:3]
        else:p=np.asarray(model["weights"])@x
        errors.append(dist(p,y))
    return dict(n=len(errors),mean=float(np.mean(errors)),median=float(np.median(errors)),
                within_5m=sum(e<=5 for e in errors))


def main():
    paths=list(archives());Random(47290).shuffle(paths);OUT.mkdir(exist_ok=True,parents=True)
    parts={"train":paths[:70],"validation":paths[70:105],"test":paths[105:]}
    frozen_json(OUT/"flight-design.json",dict(seeds={k:[p.name for p in ps] for k,ps in parts.items()},
        target="First observed player control within four seconds before a stoppage. Use only the release "
        "observation. Compare one-second straight-line travel, ballistic drag, the prior descent forecast, "
        "and ridge correction to ballistic drag. Choose on validation mean distance, then report independent test error."))
    with ProcessPoolExecutor(max_workers=3) as pool:
        datasets={k:[r for batch in pool.map(extract,ps) for r in batch] for k,ps in parts.items()}
    data=datasets["train"];x=np.asarray([r[0] for r in data]);y=np.asarray([r[1] for r in data])
    mu=x[:,1:].mean(0);sd=np.maximum(.05,x[:,1:].std(0));z=np.column_stack((np.ones(len(x)),(x[:,1:]-mu)/sd))
    residual=y-x[:,1:3]
    w=np.linalg.solve(z.T@z+np.diag([.001]+[20.]*(x.shape[1]-1)),z.T@residual)
    weights=np.vstack((w[0]-mu@(w[1:]/sd[:,None]),w[1:]/sd[:,None]));weights[1,0]+=1;weights[2,1]+=1
    old=load_match(paths[0])["features"]["restart_flight"]
    models=[dict(name="one_second"),dict(name="physics"),dict(name="prior",weights=parameters(old["path"],old["sha256"])),
            dict(name="receipt",weights=weights.T.tolist())]
    scores={m["name"]:validation(datasets["validation"],m) for m in models}
    chosen=min(models,key=lambda m:scores[m["name"]]["mean"])
    save(OUT/"flight-model.json",chosen)
    report=dict(training=len(data),validation=scores,chosen=chosen["name"],
                test=validation(datasets["test"],chosen),one_second_test=validation(datasets["test"],models[0]))
    save(OUT/"flight-report.json",report);print(report,flush=True)


if __name__=="__main__":
    main()
