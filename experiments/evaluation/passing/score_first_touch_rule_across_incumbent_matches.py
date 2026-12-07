"""Count every opportunity for the unchanged first-touch rule in verified games of the exact incumbent."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from fresh_regain_shot import reconsider
from hard_eval_metrics import comparison
from hard_evals import RUNS, TRIALS, check, identity, read, signature, verified_game
from match_store import save
import play_defensive_context_through_full_time as complete
from test_counterattack_outlet_context import cached_player


POLICY="fresh-regain-shot-census"
OUT=complete.study(POLICY)
REFERENCE=TRIALS/"defender-trailing-ball-v1/screen-1/current"


def eligible(path):
    path=Path(path)
    seed=int(path.stem[6:])
    dest=OUT/"opportunities"/path.name
    game=verified_game(path.parent,seed)
    stamp=signature(path)
    if dest.exists():
        r=read(dest)
        check(r["source_sha256"]==stamp,"Changed original match")
        return r
    rows=game["decisions"]
    offers=[]
    # Returning the original one-token action measures coverage without altering the reference path.
    for t,row in enumerate(rows):
        if row["reply"]=="s":
            reconsider(rows,t,"s",lambda prompt:"s")
            if row.get("fresh_regain_shot"):
                offers.append(t)
    rec=dict(seed=seed,source_sha256=stamp,source=str(path),current=game["score"],ticks=offers,
             decisions=len(rows),first_changed_frame=None)
    save(dest,rec)
    return rec


def discover():
    target=signature(REFERENCE/"settings.json")
    baseline=identity(REFERENCE)
    paths={}
    for proof in sorted(RUNS.rglob("verified-decisions.json")):
        folder=proof.parent
        if not (folder/"settings.json").is_file() or signature(folder/"settings.json")!=target:
            continue
        check(identity(folder)==baseline,"Same settings but different player profile")
        for r in read(proof):
            if r["verified_decisions"]==r["frames"]==3001:
                p=folder/f'match-{r["seed"]}.json'
                check(p.is_file(),"Missing verified source match")
                paths.setdefault(r["seed"],str(p))
    return [paths[s] for s in sorted(paths)]


def main():
    (OUT/"opportunities").mkdir(parents=True,exist_ok=True)
    design=OUT/"design.json"
    if not design.is_file():
        frozen_json(design,dict(fixtures=discover(),coaching=complete.settings(POLICY),source=identity(REFERENCE),
            settings=signature(REFERENCE/"settings.json"),method="Freeze every distinct verified Hard seed "
            "with identical incumbent settings, including hashes of its decision modules. Check all 3001 original "
            "inputs for eligibility. If the rule can offer an alternative, let the hosted checkpoint choose and "
            "play any changed native suffix through full time. Report all fixtures, including those that never "
            "trigger the rule, and separate the reused public fixtures from the rest of the archive."))
    design=read(design)
    check(design["coaching"]==complete.settings(POLICY) and design["source"]==identity(REFERENCE),"Changed shot context")
    with ProcessPoolExecutor(3) as pool:
        records=list(pool.map(eligible,design["fixtures"]))
    eligible_paths=[Path(r["source"]) for r in records if r["ticks"]]
    check(len(records)==len({r["seed"] for r in records}),"Duplicate fixture in first-touch census")
    print(len(records),"matches,",len(eligible_paths),"matches where Inkling sees the first-touch prompt",flush=True)
    altered={}
    if eligible_paths:
        cache=cached_player(eligible_paths[0].parent)
        try:
            played=collect(eligible_paths,POLICY,cache,OUT,complete.__file__)
        finally:
            cache.db.close()
            for sub in cache.specialists.values():
                sub.db.close()
        altered={r["seed"]:r for r in played}
        check(set(altered)=={int(p.stem[6:]) for p in eligible_paths},"Missing eligible fixture")
    public={s for b in read(REFERENCE.parents[1]/"design.json")["screen"] for s in b}
    score={}
    for label,group in (("public",[r for r in records if r["seed"] in public]),
                        ("other_archive",[r for r in records if r["seed"] not in public]),("all",records)):
        pairs=[]
        for r in group:
            a=altered.get(r["seed"],dict(r,challenger=r["current"]))
            check(a["source_sha256"]==r["source_sha256"] and a["current"]==r["current"] and a["decisions"]==3001,
                  "First-touch branch differs from original match")
            if a["first_changed_frame"] is not None:
                check(a["first_changed_frame"] in r["ticks"],"Changed input outside the frozen rule")
            pairs.append(a)
        score[label]=dict(**comparison(pairs),offered=sum(bool(r["ticks"]) for r in group),
                          opportunities=sum(len(r["ticks"]) for r in group))
        print(label,score[label]["totals"],"changed",score[label]["changed_matches"],flush=True)
    save(OUT/"census.json",score)


if __name__=="__main__":
    main()
