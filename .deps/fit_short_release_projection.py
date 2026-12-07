"""Validate target forecasts on native kicks from the matched short-pass replays."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np

from audit_short_pass_aim import OUT as PARENT
from compare_clean_defenses import frozen_json
from match_store import load_match,save
from short_pass_projection import ranked_receivers
from trace_native_concessions import source

OUT=PARENT/"project-to-contact"
GROUPS=("development","confirmation","official","test_new")
PARAMS=list(product((0,2,4,6,8,10),(2,5,8,11)))


def compute(job):
    stage,path=job
    rows=load_match(path)["decisions"]
    out=[]
    for e in json.loads((PARENT/stage/path.name).read_text()):
        s=rows[e["request"]]["state"]
        predictions=[]
        for ticks,power in PARAMS:
            choices=ranked_receivers(s,e["aim"],ticks,power)
            predictions.append((choices[0][1],choices[1][0]-choices[0][0]))
        labels=[e["arms"][arm]["kick"]["release"] if e["arms"][arm]["kick"] else -1 for arm in ("usual","hold")]
        out.append((predictions,[e["seed"],e["request"],e["estimate"],*labels]))
    return out


def dataset(stage):
    f=OUT/(stage+".npz")
    if not f.exists():
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows=[r for game in pool.map(compute,[(stage,p) for p in sorted(source(stage).glob("match-*.json"))]) for r in game]
        pred,meta=map(np.asarray,zip(*rows))
        np.savez_compressed(f,pred=pred,meta=meta)
    with np.load(f) as d:return d["pred"],d["meta"]


def summarize(data,idx,cut):
    predictions,meta=data
    predicted=predictions[:,idx,0];margin=predictions[:,idx,1]
    accurate={}
    for col,name in ((3,"usual"),(4,"hold")):
        actual=meta[:,col];kicked=actual>=0
        agreed=margin>=cut
        accurate[name]=dict(kicks=int(kicked.sum()),correct=int(np.sum(predicted==actual)),
                            nominal_correct=int(np.sum(meta[:,2]==actual)),
                            confident=int(np.sum(agreed&kicked)),confident_correct=int(np.sum(agreed&(predicted==actual))),
                            nominal_correct_same=int(np.sum(agreed&(meta[:,2]==actual))))
    return accurate


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="Use 20 development matches to fit time to contact and effective short-pass power on actual native targets when aim is held. Choose the pair with the most correct targets, then closest to four ticks and five metres. On 20 separate matches choose the smallest rating margin with at least 85 percent accuracy and 30 percent coverage of actual kicks; if absent, report that. Compare both the forecast and current receiver naming on two held-out groups totalling 40 games, for both genuinely played and artificially held headings. Promote a conditional warning only if the projected model beats the current names pooled on the held-heading trials and if confident naming achieves 80 percent precision with at least half as many predictions as on tuning, adjusted for sample size."))
    data={s:dataset(s) for s in GROUPS}
    pred,meta=data["development"];y=meta[:,4]
    idx=max(range(len(PARAMS)),key=lambda j:(int(np.sum(pred[:,j,0]==y)),-abs(PARAMS[j][0]-4),-abs(PARAMS[j][1]-5)))
    pred,meta=data["confirmation"];kicked=meta[:,4]>=0;correct=pred[:,idx,0]==meta[:,4]
    cut=None
    for value in (0,.025,.05,.075,.10,.125,.15,.20,.25):
        selected=(pred[:,idx,1]>=value)&kicked
        if selected.sum()>=.30*kicked.sum() and correct[selected].mean()>=.85:
            cut=value
            break
    groups={s:summarize(data[s],idx,cut if cut is not None else 2) for s in GROUPS}
    def totals(names,key):return sum(groups[s]["hold"][key] for s in names)
    test=GROUPS[-2:]
    coverage=totals(test,"confident")/totals(test,"kicks")
    tune=groups["confirmation"]["hold"]
    passed=(cut is not None and totals(test,"correct")>totals(test,"nominal_correct") and
            totals(test,"confident_correct")>=.8*totals(test,"confident") and coverage>=.5*tune["confident"]/tune["kicks"])
    save(OUT/"validation.json",dict(ticks=PARAMS[idx][0],power=PARAMS[idx][1],margin=cut,groups=groups,passed=passed))
    print(PARAMS[idx],cut,passed,groups,flush=True)


if __name__=="__main__":main()
