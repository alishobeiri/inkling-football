"""Estimate remaining goals, full-time wins and clean wins using visible match state."""
from concurrent.futures import ProcessPoolExecutor
from math import dist,sqrt
import numpy as np

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import fixtures
from learn_forward_loft import OUT as LOFT
from match_store import load_match,save
from shot_preparation import metres

OUT=LOFT/"remaining-game-value"
CLOCK=12


def snapshot(s):
    gf,ga=s["score"];rem=max(0,s["steps_left"])/3000
    margin=max(-4,min(4,gf-ga));lead=int(gf>ga);tie=int(gf==ga);clean=int(ga==0)
    x,y=metres(s["ball"]);side,shirt=s["possession"]
    ball=(x,y);u,v=metres(s["ball_direction"])
    ours=[metres(p) for i,p in enumerate(s["ours"]) if i and s["ours_active"][i]]
    opponents=[metres(p) for i,p in enumerate(s["theirs"]) if i and s["theirs_active"][i]]
    features=[rem,sqrt(rem),margin,lead,tie,clean,min(gf,4),min(ga,4),rem*margin,rem*lead,rem*tie,rem*clean,
        x,abs(y),int(side==0),int(side==1),int(side==-1),int(s["mode"]=="normal"),min(5,max(-5,u)),min(5,abs(v)),
        s["ball"][2],x*(side==0),x*(side==1),abs(y)*(side==0),abs(y)*(side==1),
        min(dist(ball,p) for p in ours),min(dist(ball,p) for p in opponents),
        sum(p[0]<=x for p in ours),sum(p[0]>=x for p in opponents),
        int(x<-34 and abs(y)<20),int(x>34 and abs(y)<20),float(side==0 and shirt==0),float(side==1 and shirt==0)]
    return dict(score=[gf,ga],features=features)


def samples(p):
    g=load_match(p);rows=g["decisions"];gf,ga=g["score"];result=[]
    for i in range(g["seed"]%50,len(rows),50):
        s=rows[i]["state"];z=snapshot(s);x,y=z["score"]
        result.append((z["features"],[gf-x,ga-y,int(gf>ga),int(gf>ga and ga==0)]))
    return result


def fit(x,y,n,penalty):
    a=x[:,:n];mu=a.mean(0);scale=np.maximum(a.std(0),.08)
    z=np.column_stack((np.ones(len(a)),np.clip((a-mu)/scale,-4,4)))
    reg=np.eye(z.shape[1])*penalty;reg[0,0]=0
    weights=np.linalg.solve(z.T@z+reg,z.T@y)
    return dict(n=n,mean=mu.tolist(),scale=scale.tolist(),weights=weights.tolist())


def predict(x,h):
    x=np.atleast_2d(x);z=np.clip((x[:,:h["n"]]-h["mean"])/h["scale"],-4,4)
    p=np.column_stack((np.ones(len(x)),z))@h["weights"]
    p[:,:2]=np.maximum(0,p[:,:2]);p[:,2:]=np.clip(p[:,2:],0,1);p[:,3]*=x[:,5]
    return p


def score(x,y,h):
    p=predict(x,h);return np.mean((p-y)**2,axis=0).tolist()


def projected_end(snapshot,head):
    est=predict(snapshot["features"],head)[0];est[:2]+=snapshot["score"]
    return est


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Sample evenly across 240 verified older hard matches. Fit remaining goals for/against and final win/clean-win indicators. Compare clock and score alone with the current position of the ball, pressure and defensive cover. Select regularization on forty fixtures and report squared error on eighty separate matches. The state value can reduce outcome variance when judging the changed decision after 30 seconds. Evaluate its pair differences against the real final whistle separately."))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for group,paths in fixtures().items():
            rows=[r for batch in pool.map(samples,paths) for r in batch];x,y=zip(*rows)
            data[group]=(np.array(x),np.array(y))
    x,y=data["train"];candidates=[fit(x,y,x.shape[1],v) for v in (10,75,240)]
    clock=fit(x,y,CLOCK,50);head=min(candidates,key=lambda h:sum(score(*data["tune"],h)))
    report={k:dict(n=len(a),clock=score(a,b,clock),field=score(a,b,head)) for k,(a,b) in data.items()}
    save(OUT/"model.json",dict(clock=clock,field=head));save(OUT/"report.json",report);print(report["held"],flush=True)


if __name__=="__main__":main()
