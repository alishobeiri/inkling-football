"""Select a defensive call when the geometry of the pass makes it work on matched replays."""
from collections import Counter
import json,sys
from audit_final_receptions import OUT
from probe_final_reception import MODES,TRACK,stats,good
from match_store import save

def flags(r):
    v=r["info"];depth=(1+v["dest"][0])*54.4;width=abs(v["dest"][1])*54.4
    return dict(box=depth<18 and width<20,central=width<12,deep=depth<28,
                early=v["eta"]>=10,soon=v["eta"]<10,high_confidence=v["confidence"]>=.83,
                close=v["best_gap"]<7,long_recovery=v["our_gap"]>13,
                clear_advantage=v["our_gap"]-v["best_gap"]>=6,wide=width>=12)
def compare(rs,mode):
    report={}
    for level in ("all","medium","hard"):
        sub=[r for r in rs if level=="all" or r["level"]==level]
        b,a=(stats(sub,m) for m in ("usual",mode))
        report[level]=dict(positions=len(sub),fixtures=len({(r["seed"],r["level"]) for r in sub}),
                           usual=b,alternative=a,delta={k:a[k]-b[k] for k in ("gf","ga","entry","regain","ours_first")})
    return report
def accept(report):
    v=report["all"];d=v["delta"]
    return (good(v["usual"],v["alternative"]) and min(report[l]["delta"]["gf"] for l in ("hard","medium"))>=-1
            and max(report[l]["delta"]["ga"] for l in ("hard","medium"))<=1)
def run(kind,stage):
    prefix="mark-" if kind=="mark" else "";modes=TRACK if kind=="mark" else MODES
    assert (OUT/(prefix+stage+".json")).exists()
    rs=[r for l in ("medium","hard") for p in sorted((OUT/(prefix+stage+"-"+l)).glob("seed-*.json")) for r in json.loads(p.read_text())["records"]]
    dest=OUT/(prefix+"condition-"+stage+".json")
    if stage=="train":
        candidates=[]
        for mode in modes[1:]:
            for flag in ("always",*flags(rs[0])):
                sub=rs if flag=="always" else [r for r in rs if flags(r)[flag]]
                result=compare(sub,mode)
                if accept(result):
                    d=result["all"]["delta"]
                    rank=(-4*d["ga"]+2*d["gf"]-.5*d["entry"]+.2*d["regain"],len(sub))
                    candidates.append((rank,mode,flag,result))
        candidates.sort(key=lambda c:c[0],reverse=True)
        v=candidates[0] if candidates else None
        save(dest,dict(selection=dict(mode=v[1],condition=v[2],results=v[3]) if v else None,eligible=len(candidates),
            criteria="One observable geometric condition; original 10-second score and recovery criteria, and limit either difficulty to at most one extra concession or one lost goal for. Freeze before evaluating any reserve results."))
        print(kind,stage,None if not v else (v[1],v[2],v[3]["all"]["delta"]),flush=True)
    else:
        pick=json.loads((OUT/(prefix+"condition-train.json")).read_text())["selection"]
        if not pick:return
        mode,k=pick["mode"],pick["condition"]
        v=compare(rs if k=="always" else [r for r in rs if flags(r)[k]],mode)
        save(dest,dict(passed=accept(v),mode=mode,condition=k,results=v))
        print(kind,stage,accept(v),mode,k,v["all"]["delta"],flush=True)
if __name__=="__main__":run(*sys.argv[1:])
