"""Estimate action value from ordinary hard matches and validate the ranking on paired native forks."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from audit_pre_receipt_motion import groups
from collect_forward_pass_returns import OUT as EXTRA
from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import fixtures
from learn_forward_loft import scene,OUT as LOFT
from match_store import load_match,save
from play_crowded_warning import read
from rank_passes_at_full_time import coordinates

OUT=LOFT/"logged-action-value"
LABELS=("gf","ga","own_half_loss","advanced","outlet")
UTILITY=np.array([1.,-1.5,-.20,.15,0.])


def extract(path):
    g=load_match(path);rows=g["decisions"];out=[];last={}
    for i,r in enumerate(rows[:-300]):
        s=r["state"];n=s["active"];k=r["reply"]
        if s["score"][1]:break
        if (not n or k not in ("6","h") or s["mode"]!="normal" or s["possession"]!=[0,n] or s["ball"][0]>=0
                or i-last.get((n,k),-100)<10):continue
        if k=="h" and any(o["reply"]=="h" and o["state"]["possession"]==[0,n] for o in rows[max(0,i-3):i]):continue
        opportunity=scene(rows,i)
        if not opportunity or opportunity[1]["room"]<2 or not opportunity[3]:continue
        last[n,k]=i
        loss=progress=outlet=False
        for o in rows[i+1:i+51]:
            ns=o["state"];side,shirt=ns["possession"]
            if ns["mode"]!="normal" or ns["score"]!=s["score"]:break
            if side==1:loss=ns["ball"][0]<0;break
            if side==0:
                outlet|=shirt!=n;progress|=(ns["ball"][0]-s["ball"][0])*54.4>=8
        end=rows[i+300]["state"]["score"];gf,ga=[b-a for a,b in zip(s["score"],end)]
        out.append(dict(seed=g["seed"],tick=i,button=k,x=coordinates(rows,i),y=[gf,ga,int(loss),int(progress),int(outlet)]))
    return out


def fit(rows,penalty):
    x=np.array([r["x"] for r in rows]);y=np.array([r["y"] for r in rows])
    mu=x.mean(0);scale=np.maximum(x.std(0),.15);z=np.clip((x-mu)/scale,-4,4)
    # Give the comparison a distinct action intercept and slopes, sharing the state main effects.
    a=np.asarray([r["button"]=="h" for r in rows],float)[:,None];a-=a.mean()
    design=np.column_stack((np.ones(len(z)),z,a,a*z));reg=np.eye(design.shape[1])*penalty;reg[0,0]=0;reg[len(mu)+1,len(mu)+1]=penalty*.1
    beta=np.linalg.solve(design.T@design+reg,design.T@y)
    return dict(mean=mu.tolist(),scale=scale.tolist(),frac=float(np.mean([r["button"]=="h" for r in rows])),weights=beta.tolist())


def predictions(x,k,head):
    x=np.atleast_2d(x);z=np.clip((x-head["mean"])/head["scale"],-4,4)
    a=np.ones((len(z),1))*((k=="h")-head["frac"])
    p=np.column_stack((np.ones(len(z)),z,a,a*z))@head["weights"]
    p[:,:2]=np.maximum(0,p[:,:2]);p[:,2:]=np.clip(p[:,2:],0,1)
    return p


def error(rows,head):
    errors=[]
    for k in ("6","h"):
        subset=[r for r in rows if r["button"]==k];x=np.array([r["x"] for r in subset]);y=np.array([r["y"] for r in subset])
        errors.append(np.mean((predictions(x,k,head)-y)**2,axis=0))
    return float(np.mean(errors))


def paired(group,mode,head,cut):
    paths=groups()[group];pair=[]
    for p in paths:
        folder=EXTRA/group if mode=="random" else LOFT/(mode+"-replay")/(mode+"-"+group)
        cases=[r for r in read(folder/p.name.replace("match-","seed-"))["records"] if r["chosen"]=="h"]
        if not cases:continue
        rows=load_match(p)["decisions"]
        for r in cases:
            x=coordinates(rows,r["tick"]);pred=(predictions(x,"h",head)-predictions(x,"6",head))[0]
            a,b=r["arms"]["current"],r["arms"]["read"]
            pair.append(dict(seed=r["seed"],tick=r["tick"],value=float(pred@UTILITY),
                picked=bool(pred@UTILITY>=cut),delta=[int(b[k])-int(a[k]) for k in LABELS]))
    return pair


def score(cases):
    chosen=[r for r in cases if r["picked"]];s=np.array([r["delta"] for r in chosen]).reshape((-1,len(LABELS))).sum(axis=0)
    return dict(n=len(cases),offered=len(chosen),fixtures=len({r["seed"] for r in chosen}),**dict(zip(LABELS,s.tolist())),
                passed=bool(len(chosen)>=5 and s[1]<=0 and s[0]-s[1]>=0 and s[2]<=0 and (s[1]<0 or s[0]-s[1]>0)))


def main():
    OUT.mkdir(exist_ok=True);paths=fixtures()
    frozen_json(OUT/"design.json",dict(samples={k:[p.name for p in ps] for k,ps in paths.items()},method=
        "Fit the 30-second goals for/against and five-second turnover, progression and teammate outlet conditional on the logged native button. Use 120 verified older hard games, select ridge penalty on 40 separate games, report predictive error on another 80. Natural action assignment can be confounded. Test its actual action ranking by replaying both controls on the later reference-screen, reference-first and no-teacher student-second native cases. Use the 65th percentile of the logged tuning score differences as the cutoff and require its value to be positive. Keep the rule frozen. To justify trying the context live, require at least five offers, no extra concessions or home losses and higher net goals or fewer concessions on student-second and a separate sixty-game sample."))
    data={}
    with ProcessPoolExecutor(3) as pool:
        for k,ps in paths.items():
            f=OUT/(k+"-data.json")
            if not f.is_file():save(f,[r for rs in pool.map(extract,ps) for r in rs])
            data[k]=read(f)
    heads=[fit(data["train"],n) for n in (8,35,120)]
    head=min(heads,key=lambda h:error(data["tune"],h))
    tune_x=[r["x"] for r in data["tune"]];d=(predictions(tune_x,"h",head)-predictions(tune_x,"6",head))@UTILITY
    cut=max(.01,float(np.quantile(d,.65)));frozen_json(OUT/"model.json",dict(head=head,cut=cut))
    results={}
    for group,mode in (("screen","reference"),("first","reference"),("second","student"),("random","random")):
        if group=="random" and not all((EXTRA/group/p.name.replace("match-","seed-")).is_file() for p in groups()[group]):break
        cases=paired(group,mode,head,cut);save(OUT/(group+"-paired.json"),cases);results[group]=score(cases)
    report=dict(n={k:len(v) for k,v in data.items()},mse={k:error(v,head) for k,v in data.items()},cut=cut,paired=results)
    save(OUT/"report.json",report);print(report,flush=True)


if __name__=="__main__":main()
