"""Distinguish attempted regains from giveaways in the possessions preceding conceded goals."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from match_store import load_match, save
from play_first_touch_context import OUT as PRIOR
from test_contact_refresh import OUT
from trace_native_concessions import scan

DEST=OUT/"own-half-contact-review"
KICKS={"short pass","long pass","high pass","shot","header"}


def analyze(job):
    path,events,old_cache=job
    g=load_match(path);rows=[*g["decisions"],dict(state=g["final_state"])]
    if old_cache is None:
        physical=scan((path,DEST/"contacts"))
    else:
        physical=json.loads(old_cache.read_text())
    assert physical["seed"]==g["seed"] and physical["score"]==g["score"]
    out=[]
    for e in events:
        assert e["goal"] in physical["conceded"]
        last=e["origin_tick"];shirt=e["shirt"];first=last-e["touch_ticks"]+1
        before="restart_or_unknown"
        for j in range(first-1,-1,-1):
            s=rows[j]["state"]
            if s["mode"]!="normal" or s["score"]!=e["before"]:break
            side,n=s["possession"]
            if side>=0:
                before="opponent" if side==1 else "same_player" if n==shirt else "teammate"
                break
        after=next((j for j in range(last+1,e["goal"]+1) if rows[j]["state"]["possession"][0]==1),e["goal"])
        touches=[x for x in physical["touches"] if first-1<=x["tick"]<=min(after+1,last+8)]
        opposing=next((x["ms"] for x in touches if x["team"]==1 and x["tick"]>=last),None)
        own=[x for x in touches if x["team"]==0 and x["shirt"]==shirt and (opposing is None or x["ms"]<opposing)]
        kicks=[x for x in own if x["type"]=="kicked" and x["action"] in KICKS]
        if kicks:
            kind="released_"+kicks[-1]["action"].replace(" ","_")
        elif before=="opponent" and e["touch_ticks"]<=5:
            kind="brief_regain_without_kick"
        elif before=="teammate" and e["touch_ticks"]<=5:
            kind="brief_teammate_receipt_without_kick"
        else:kind="other_loss_without_kick"
        out.append(dict(**e,previous_owner=before,observed_contacts=[x["action"] for x in own],
                        recorded_release=kicks[-1]["action"] if kicks else None,kind=kind))
    return out


def main():
    (DEST/"contacts").mkdir(parents=True,exist_ok=True)
    study=json.loads((OUT/"current-concessions.json").read_text())
    arm=study["selected_in_refresh_study"];by_seed=defaultdict(list)
    for e in study["records"]:
        if e["origin"]=="own_half_turnover":by_seed[e["seed"]].append(e)
    jobs=[]
    for seed,events in sorted(by_seed.items()):
        if seed<19225:
            p=next(PRIOR.glob(f"*/coached/match-{seed}.json"))
            cache=OUT/"scoreless-attacks/contacts"/p.name
            assert cache.exists()
        else:
            p=next(OUT.glob(f"*/{arm}/match-{seed}.json"));cache=None
        jobs.append((p,events,cache))
    with ProcessPoolExecutor(2) as pool:
        records=[r for group in pool.map(analyze,jobs) for r in group]
    summary=dict(all=Counter(r["kind"] for r in records),first=Counter(r["kind"] for r in records if r["first"]),
                 previous=Counter(r["previous_owner"] for r in records),
                 physically_touched=sum(bool(r["observed_contacts"]) for r in records))
    save(DEST/"report.json",dict(summary=summary,records=records))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":main()
