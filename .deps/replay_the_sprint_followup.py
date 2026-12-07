"""Isolate the next sprint decision on the frozen player's actual defensive trajectories."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_danger_receipt_evals import metrics
from hard_evals import check, read, signature, verified_game
from match_store import save
from play_defensive_context_through_full_time import PARENT, study
from read_the_duel_after_releasing_sprint import GUIDE, menu
from reassess_speed_after_braking import DELAY, SYSTEM, reconsider
from replay_box_entry_choices import fixtures
from test_counterattack_outlet_context import cached_player


POLICY="reassess-duel-speed"
OUT=PARENT/"replay-actual-sprint-followups"
WINDOW=50


def cases(job):
    from football_loop import state
    group,policy,path=job
    dest=OUT/group/path.name
    seed=int(path.stem[6:])
    packet=study(policy)/policy/f"seed-{seed}.json"
    stamps=dict(source=signature(path),candidate=signature(packet))
    if dest.exists():
        result=read(dest)
        check(result["hashes"]==stamps,"Different speed continuation")
        return result
    r=read(packet)["records"][0]
    g=verified_game(path.parent,seed)
    check(r["source_sha256"]==stamps["source"],"Independent goal histories differ")
    rows=g["decisions"]
    tape=controls(r, "".join(q["reply"] for q in rows))
    changes={c["tick"]:c for c in r["changes"]}
    due={t+DELAY:t for t,c in changes.items() if c["key"]=="R" and t+DELAY+WINDOW<=len(rows)}
    records=[]
    if due:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                timeline=[]
                snaps={}
                for t,button in enumerate(tape):
                    s=state(raw,g["view"],g["features"])
                    if r["first_changed_frame"] is None or t<=r["first_changed_frame"]:
                        check(s==rows[t]["state"],"Different prefix on sprint replay")
                    timeline.append(s)
                    if t in due:
                        snaps[t]=env.get_state()
                    raw=env.step(ids[keys[button]])[0][0]
                final=state(raw,g["view"],g["features"])
                timeline.append(final)
                check(final["score"]==r["challenger"] and state_hash(final)==r["end"],"Different full-time sprint replay")
                view=dict(decisions=[dict(state=s) for s in timeline])
                for t,start in sorted(due.items()):
                    current=changes.get(t,{}).get("original",tape[t])
                    asked=[]
                    def original_choice(prompt):
                        asked.append(prompt)
                        return tape[t]
                    view["speed_recheck"]=t
                    chosen=reconsider(view,t,current,original_choice)
                    check(chosen==tape[t],"Reconstructed follow-up differs from live input")
                    if not asked:
                        continue
                    check(len(asked)==1 and asked[0][0]["content"]==SYSTEM,"Unexpected sprint review menu")
                    arms={}
                    for button in (current,"r"):
                        buttons=[button,*tape[t+1:t+WINDOW]]
                        repetitions=[]
                        for _ in range(1 if button==tape[t] else 2):
                            env.set_state(snaps[t])
                            repetitions.append([state(env.step(ids[keys[b]])[0][0],g["view"],g["features"]) for b in buttons])
                        z=repetitions[-1]
                        check(z==(timeline[t+1:t+WINDOW+1] if button==tape[t] else repetitions[0]),
                              "Five-second follow-up does not reproduce")
                        arms[button]=dict(**metrics(timeline[t],z),sprint_applied="sprint" in z[0]["sticky"])
                    before,now=timeline[start],timeline[t]
                    records.append(dict(tick=t,initial_release=start,usual_direction=current,chosen=tape[t],
                                        same_defender=before["active"]==now["active"],owner_changed=before["possession"]!=now["possession"],
                                        original_text=asked[0][1]["content"],revised_text=menu(before,now,current),arms=arms))
            finally:
                env.close()
    result=dict(seed=seed,hashes=stamps,cases=records)
    save(dest,result)
    return result


def summarize(events, choices):
    c=Counter()
    for e,k in zip(events,choices,strict=True):
        v=e["arms"][k]
        c.update(reviews=1,resumed=int(k=="r"),goals_for=int(v["scored"]),conceded=int(v["conceded"]),
                 recovered=int(v["regain"] is not None))
    return c


def score(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(15)
    events=[c for path in paths for c in read(OUT/group/path.name)["cases"]]
    cache=cached_player(paths[0].parent)
    try:
        def choose(e):
            check(cache.choose(e["original_text"],SYSTEM)==e["chosen"],"Different hosted choice for the same sprint review")
            picked=cache.choose(e["revised_text"],GUIDE)
            check(picked in e["arms"],"Unlisted new speed button")
            return picked
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(choose,events))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    original=[e["chosen"] for e in events]
    a,b=(summarize(events,ps) for ps in (original,picks))
    saved=sum(e["arms"][k]["conceded"] and not e["arms"][j]["conceded"] for e,k,j in zip(events,original,picks,strict=True))
    introduced=sum(e["arms"][j]["conceded"] and not e["arms"][k]["conceded"] for e,k,j in zip(events,original,picks,strict=True))
    record=dict(matches=len(paths),changed=sum(a!=b for a,b in zip(original,picks,strict=True)),
                changed_defender=sum(not e["same_defender"] for e in events),changed_owner=sum(e["owner_changed"] for e in events),
                original=a,revised=b,saved=saved,introduced=introduced,
                steer=summarize(events,[e["usual_direction"] for e in events]),sprint=summarize(events,["r"]*len(events)))
    save(OUT/(group+"-picks.json"),picks)
    save(OUT/(group+"-result.json"),record)
    print(group,record,flush=True)


def main():
    batches=fixtures()
    phases=[("public",POLICY,batches["public"]),("archived",POLICY+"-archive",batches["archived"])]
    if sys.argv[1:]==["score"]:
        for group,_,paths in phases:
            score(group,paths)
        return
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(evaluator=signature(Path(__file__)),context=signature(Path(menu.__code__.co_filename)),
        fixtures={g:list(map(str,paths)) for g,_,paths in phases},coach=read(study(POLICY)/"design.json")["coaching"],
        method="Reconstruct the frozen player's exact full-time tape. At every actual six-tick sprint review with five "
               "seconds left, compare resuming sprint with the original steering direction. Verify the recorded branch "
               "against the full tape and repeat the other branch twice. Give Inkling either its original input "
               "or the change in carrier, defender and distance since release. Compare goal totals and stable recoveries."))
    with ProcessPoolExecutor(2) as pool:
        for group,policy,paths in phases:
            while not (study(policy)/"scorecard.json").exists():
                sleep(15)
            (OUT/group).mkdir(exist_ok=True)
            games=list(pool.map(cases,[(group,policy,p) for p in paths]))
            print(group,len(games),sum(len(g["cases"]) for g in games),"reviews",flush=True)


if __name__=="__main__":
    main()
