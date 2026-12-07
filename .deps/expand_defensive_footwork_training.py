"""Collect fresh action comparisons from earlier development games, separated by match seed."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import opening
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from hard_evals import HARD, TRIALS, check, read, signature
from match_store import load_match,save
from qualify_inkling import ROOT
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE, buttons, outcome


OUT=NATIVE/"additional-development-games"
HORIZON=120
EXCLUDED=("confirm","reliability","fresh","holdout","held","test","valid")


def order(value):
    return sha256(f"box entry training expansion 60658 {value}".encode()).digest()


def select_sources():
    archive=ROOT/"runs/hard-development"
    sources=sorted(archive.rglob("verified-decisions.json"))
    used={int(p.stem[6:]) for group in fixtures().values() for p in group}
    used.update(s for f in TRIALS.glob("*/design.json") for phase in ("confirmation","reliability")
                for block in read(f).get(phase,[]) for s in block)
    def protected(f):
        return any(k.startswith(EXCLUDED) for k in f.relative_to(archive).parts)
    for f in sources:
        if protected(f):
            used.update(r["seed"] for r in read(f))
    available={}
    for f in sources:
        parts=f.relative_to(archive).parts
        if protected(f) or not any(p in ("development","train","training","screen") or p.startswith("screen-") for p in parts):
            continue
        settings=f.with_name("settings.json")
        if not settings.is_file():
            continue
        cfg=read(settings)
        if cfg.get("scenario")!=HARD or cfg.get("view")!=12 or cfg.get("interval")!=1:
            continue
        for proof in read(f):
            seed=proof["seed"]
            if seed in used or proof.get("verified_decisions")!=3001:
                continue
            path=f.with_name(f"match-{seed}.json")
            if path.is_file():
                available.setdefault(seed,path)
    ordered=sorted(available,key=order)
    check(len(ordered)>=200,"Insufficient distinct historical development fixtures")
    return {k:[str(available[s].relative_to(ROOT)) for s in subset] for k,subset in
            (("train",ordered[:160]),("tune",ordered[160:200]))}


def play(job):
    from football_loop import state
    group,relative=job
    path=ROOT/relative
    dest=OUT/group/path.name
    src=signature(path)
    if dest.exists():
        check(read(dest)["source"]==src,"Historical training trace changed")
        return
    game=load_match(path)
    rows=game["decisions"]
    valid=next(r for r in read(path.parent/"verified-decisions.json") if r["seed"]==game["seed"])
    check(game["finished"] and game["view"]==12 and len(rows)==valid["verified_decisions"]==3001 and
          valid["score"]==game["score"],"Different historical hosted game")
    memory={}
    cues=[t for t,r in enumerate(rows[:len(rows)-HORIZON+1]) if opening(memory,t,r["state"])]
    selected=set(sorted(cues,key=lambda t:order(f"{game['seed']}/{t}"))[:2])
    events=[]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            raw=env.reset()[0]
            for t,row in enumerate(rows):
                s=row["state"]
                check(state(raw,game["view"],game["features"])==s,"Historical observation failed native verification")
                if t in selected:
                    snap=env.get_state()
                    usual=row["reply"]
                    tail=[ids[z["action"]] for z in rows[t+1:t+HORIZON]]
                    arms={}
                    for key in buttons(s,usual):
                        env.set_state(snap)
                        commands=[ids[keys[key]],*tail]
                        future=[state(env.step(a)[0][0],game["view"],game["features"]) for a in commands]
                        if key==usual:
                            exact=[z["state"] for z in rows[t+1:t+HORIZON+1]]
                            if len(exact)<HORIZON:
                                exact.append(game["final_state"])
                        else:
                            env.set_state(snap)
                            exact=[state(env.step(a)[0][0],game["view"],game["features"]) for a in commands]
                        check(exact==future,"Alternate defensive input failed native verification")
                        arms[key]={"5s":outcome(s,future[:50]),"12s":outcome(s,future)}
                    events.append(dict(tick=t,usual=usual,arms=arms))
                    env.set_state(snap)
                raw=env.step(ids[row["action"]])[0][0]
            check(state(raw,game["view"],game["features"])==game["final_state"],"Different final whistle")
        finally:
            env.close()
    save(dest,dict(source=src,match=relative,seed=game["seed"],available=len(cues),events=events))


def main():
    OUT.mkdir(exist_ok=True)
    manifest=OUT/"games.json"
    if not manifest.exists():
        frozen_json(manifest,select_sources())
    chosen=read(manifest)
    check(len({Path(p).stem for group in chosen.values() for p in group})==200,"Repeated expansion seed")
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),sources=signature(manifest),
        method="Use 160 additional training seeds and 40 tuning seeds from explicitly named historical Hard "
        "development or screen groups. Exclude all 200 existing footwork seeds, protected Hard-suite fixtures "
        "and seeds in recognized historical confirmation or holdout folders. Select fixtures by seeded hash, "
        "without using their scores. In each, select up to two box entries by a second hash. Verify all 3,001 "
        "observations plus the final whistle. Change one available native button, repeat the alternative and "
        "keep subsequent inputs fixed. Report five- and twelve-second consequences separately."))
    with ProcessPoolExecutor(2) as pool:
        for group,paths in chosen.items():
            (OUT/group).mkdir(exist_ok=True)
            list(pool.map(play,[(group,p) for p in paths]))
            records=[read(OUT/group/Path(p).name) for p in paths]
            events=[e for r in records for e in r["events"]]
            report=dict(matches=len(records),observed_entries=sum(r["available"] for r in records),replayed=len(events),
                verified_inputs=sum(len(e["arms"]) for e in events),
                changes_concession={h:sum(len({z[h]["conceded"] for z in e["arms"].values()})>1 for e in events)
                                    for h in ("5s","12s")})
            save(OUT/(group+"-result.json"),report)
            print(group,report,flush=True)


if __name__=="__main__":
    main()
