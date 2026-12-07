"""Learn where an early outlet, clearance, tackle or sprint release helps from paired simulator returns."""
import json,sys
from compare_clean_defenses import frozen_json
from fit_lead_receptions import value
from match_store import save
from probe_precontact_buttons import OUT,files

BUTTONS=("p","h","t","R")
REGIONS=("all","within_2m","tight_rival","outside_box","our_box")


def records(group):
    return [r for p in files()[group] for r in json.loads((OUT/group/p.name).read_text())["records"]]


def use(r,rule):
    region=rule["region"]
    ok=(region=="all" or region=="within_2m" and r["gap"]<=2 or region=="tight_rival" and r["pressure"]<=1.5
        or region=="outside_box" and r["depth"]>=17 or region=="our_box" and r["depth"]<17)
    return rule["button"] if ok and rule["button"] in r["opts"] else r["usual"]


def metrics(pairs):
    out=dict(n=0,changes=0,gf=0,ga=0,secure=0,own=0,opp=0,box=0,teammate=0,restarts=0,return_sum=0.)
    for r,k in pairs:
        a=r["arms"][k];out["n"]+=1;out["changes"]+=k!=r["usual"]
        for field in ("gf","ga","secure","own","opp","box","teammate"):out[field]+=a[field]
        out["restarts"]+=a["restart"] in (3,6)
        out["return_sum"]+=value(a)
    out["return_sum"]=round(out["return_sum"],4)
    return out


def assess(rows,rule):
    return metrics((r,use(r,rule)) for r in rows)


def baseline(rows):return metrics((r,r["usual"]) for r in rows)


def fit(rows):
    old=baseline(rows);best=None;bestscore=0
    for k in BUTTONS:
        for region in REGIONS:
            rule=dict(button=k,region=region)
            games={r["seed"] for r in rows if use(r,rule)!=r["usual"]}
            s=assess(rows,rule)
            if len(games)<6 or s["changes"]<14 or s["ga"]>old["ga"] or s["secure"]<old["secure"] or s["restarts"]>old["restarts"]+1:
                continue
            lift=s["return_sum"]-old["return_sum"]-(.5 if region!="all" else 0)
            if lift>bestscore:best,bestscore=rule,lift
    return best


if __name__=="__main__":
    frozen_json(OUT/"fit-design.json",dict(method="Learn one available button and eligibility region. Require at least fourteen changed "
        "windows in six games, no added goals against, no fewer five-tick recoveries and at most one extra free kick/penalty restart. Penalize "
        "a location split by half a reward point. Require positive match-held-out crossfit return. Freeze ahead of validation, then require "
        "positive independent return without additional goals against and either more secure recoveries or improved goal difference."))
    dev=records("development");rule=fit(dev);oof=[]
    for fold in range(5):
        model=fit([r for r in dev if r["seed"]%5!=fold])
        for r in dev:
            if r["seed"]%5==fold:oof.append((r,use(r,model) if model else r["usual"]))
    a=baseline(dev);cross=metrics(oof)
    if rule:
        frozen_json(OUT/"policy.json",rule)
    else:
        save(OUT/"fit.json",dict(development=a,crossfit=cross,qualified=False))
    if rule and "--development" not in sys.argv:
        held=records("validation");b=baseline(held);c=assess(held,rule)
        passed=(cross["return_sum"]>a["return_sum"] and c["return_sum"]>b["return_sum"] and
                c["ga"]<=b["ga"] and (c["secure"]>b["secure"] or c["gf"]-c["ga"]>b["gf"]-b["ga"]))
        out=dict(rule=rule,development=dict(usual=a,selected=assess(dev,rule),crossfit=cross),validation=dict(usual=b,selected=c),qualified=passed)
        save(OUT/"fit.json",out)
        print(json.dumps(out))
    else:
        print(rule,a,cross)
