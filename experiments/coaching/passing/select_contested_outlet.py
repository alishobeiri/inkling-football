"""Fit one physically interpretable first-touch condition on paired development branches."""
from collections import Counter
import json,sys
from probe_contested_outlet import OUT,BASE,MODES
from contact_risk import conditions
from match_store import load_match,save

def data(group, output=OUT):
    folder=BASE/("confirmation" if group=="development" else "development")
    out=[]
    for level in ("hard","medium"):
        for p in sorted((output/(group+"-"+level)).glob("seed-*.json")):
            match=load_match(folder/level/"guard"/p.name.replace("seed-","match-"))
            for r in json.loads(p.read_text())["records"]:
                row=match["decisions"][r["tick"]]
                out.append(dict(**r,flags=conditions(row["state"]),level=level))
    return out

def counts(rows,mode,condition):
    result={}
    for level in ("hard","medium","all"):
        records=[r for r in rows if (condition=="always" or r["flags"][condition]) and (level=="all" or r["level"]==level)]
        report={}
        for arm in ("usual",mode):
            report[arm]={k:sum(r["outcomes"][arm][k] for r in records) for k in ("ga","gf","secured","retained_ticks","exited","lost")}
        report.update(positions=len(records),seeds=len({(r["level"],r["seed"]) for r in records}),
                      affected=sum(r["outcomes"][mode]!=r["outcomes"]["usual"] for r in records),
                      delta={k:report[mode][k]-v for k,v in report["usual"].items()})
        result[level]=report
    return result
def accepted(v):
    a=v["all"];d=a["delta"]
    return (a["affected"]>=12 and a["seeds"]>=6 and d["ga"]<=0 and d["gf"]>=0 and d["secured"]>=0
            and (d["ga"]<0 or d["exited"]>0) and all(r["delta"]["ga"]<=1 for r in (v["hard"],v["medium"])))
def score(v):
    d=v["all"]["delta"]
    return -5*d["ga"]+2*d["gf"]+.50*d["exited"]+.25*d["secured"]
def run(stage, output=OUT, modes=MODES):
    assert (output/(stage+".json")).exists()
    rows=data(stage,output)
    if stage=="development":
        ranked=[]
        for condition in ("always",*rows[0]["flags"]):
            for mode in modes[1:]:
                v=counts(rows,mode,condition)
                if accepted(v):ranked.append(dict(mode=mode,condition=condition,value=score(v),results=v))
        ranked.sort(key=lambda e:e["value"],reverse=True)
        broad=[dict(mode=m,results=counts(rows,m,"always")) for m in modes[1:]]
        fixed=ranked[0] if ranked else None
        save(output/"context-selection.json",dict(frozen=fixed,broad=broad,eligible=len(ranked),
             method="One pre-touch condition only. Min 12 changed outcomes across at least 6 fixtures; require no more concessions, no fewer goals for or secure recoveries, and either fewer conceded goals or more exits to halfway. At most one extra concession on either difficulty. Test the highest ranked condition once on reserved games."))
        print(None if fixed is None else (fixed["mode"],fixed["condition"],fixed["results"]["all"]))
    else:
        fixed=json.loads((output/"context-selection.json").read_text())["frozen"]
        if not fixed:return
        v=counts(rows,fixed["mode"],fixed["condition"])
        passed=accepted(v)
        save(output/"context-validation.json",dict(mode=fixed["mode"],condition=fixed["condition"],passed=passed,results=v))
        print(passed,fixed["mode"],fixed["condition"],v)
if __name__=="__main__":run(sys.argv[1])
