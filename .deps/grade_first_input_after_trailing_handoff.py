"""Keep the switch fixed and compare the first input by the newly controlled defender."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from math import dist
from pathlib import Path
from statistics import median
import sys
from time import sleep

from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from defend_the_ball_carrier_at_the_box import options
from defensive_switch import SWITCH_RULES
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_danger_receipt_evals import metrics
from hard_evals import check, read, signature, verified_game
from match_store import save
from phase_controls import keys_for
from play_defensive_context_through_full_time import study
from pressure_controls import PRESSURE_RULES
from replay_box_entry_choices import fixtures
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import projected
from shot_preparation import M, metres
from test_counterattack_outlet_context import cached_player


POLICY="handoff-trailing-marker"
OUT=study(POLICY)/"first-input-after-switching"
WINDOW=50
GUIDE=("You just switched defenders near our goal. The previous defender can still challenge the runner. "
       "Decide whether your newly controlled player should close down the carrier or cover his route to goal. "
       "You can release a press at the following decisions. "+PRESSURE_RULES+" "+SWITCH_RULES+BALANCED_SUFFIX)


def menu(s,previous,usual):
    n=s["active"]
    runner=s["possession"][1]
    ball=metres(s["theirs"][runner])
    goal=(-M,0)
    me,old=(metres(s["ours"][j]) for j in (n,previous))
    cover=options(s,usual)["cover"]
    offered={"usual":usual,"press":"c","cover":cover}
    choices={}
    controls=keys_for(True,True,True)
    for name,b in offered.items():
        if b in choices or (name=="press" and "pressure" in s["sticky"]):
            continue
        choices[b]=name
    projection=dist(projected(s,"ours",n,4),projected(s,"theirs",runner,4))
    labels={"usual":"continue "+controls[usual].replace("_"," "),"press":"start pressing the carrier",
            "cover":"move "+controls[cover].replace("_"," ")+" toward the shooting lane"}
    text=(f'Control switched from #{previous} to @ #{n}. Their #{runner} is {dist(ball,goal):.1f} m from our goal. '
          f'Our previous marker is {dist(old,ball):.1f} m from him. @ is {dist(me,ball):.1f} m from him now, '
          f'projected {projection:.1f} m away in 0.4 s, and {dist(me,goal):.1f} m from goal. '
          + " | ".join(f'{b}={labels[name]}' for b,name in choices.items()))
    return choices,text


def inspect(job):
    from football_loop import state
    group,path=job
    seed=int(path.stem[6:])
    policy=POLICY if group=="public" else POLICY+"-archive"
    packet=study(policy)/policy/f"seed-{seed}.json"
    while not packet.exists():
        sleep(10)
    dest=OUT/group/path.name
    hashes=[signature(path),signature(packet)]
    if dest.exists():
        saved=read(dest)
        check(saved["hashes"]==hashes,"Different handoff match")
        return saved
    r=read(packet)["records"][0]
    check(r["source_sha256"]==hashes[0],"Handover match came from another kickoff")
    offers={e["tick"]:e for e in r["trailing_handoffs"] if e["key"]=="w" and e["original"]!="w"}
    cases=[]
    if offers:
        g=verified_game(path.parent,seed)
        # Add the native press/release buttons for the replay and decode its expanded sticky state.
        native_features=dict(g["features"],pressure=True)
        rows=g["decisions"]
        tape=controls(r,"".join(x["reply"] for x in rows))
        with simulator_slot():
            env,keys,ids=setup(dict(g,features=native_features),path)
            try:
                raw=env.reset()[0]
                states=[]
                snaps={}
                for t,button in enumerate(tape):
                    s=state(raw,g["view"],native_features)
                    states.append(s)
                    if t-1 in offers and t+WINDOW<=len(tape):
                        snaps[t]=env.get_state()
                    raw=env.step(ids[keys[button]])[0][0]
                states.append(state(raw,g["view"],native_features))
                check(state_hash(states[-1])==r["end"] and states[-1]["score"]==r["challenger"],"Different final outcome")
                for t,snap in snaps.items():
                    before,s=states[t-1:t+1]
                    old=offers[t-1]["previous"]
                    check(tape[t-1]=="w" and old==before["active"],"Different original switch")
                    future=states[t+1:t+WINDOW+1]
                    normal=metrics(s,future)
                    base=dict(switch_tick=t-1,previous=old,controlled=s["active"],actual_first=tape[t],
                              arms={"usual":normal},menu=None,choices={tape[t]:"usual"})
                    cases.append(base)
                    if (s["active"] in (0,old) or s["mode"]!="normal" or s["score"]!=before["score"]
                            or s["possession"]!=before["possession"] or s["possession"][0]!=1):
                        continue
                    choices,text=menu(s,old,tape[t])
                    base.update(choices=choices,menu=text,pressure_before="pressure" in s["sticky"])
                    for b,name in choices.items():
                        if name=="usual":
                            if b=="c":
                                base["press_applied"]="pressure" in future[0]["sticky"]
                            continue
                        seq=[b,*tape[t+1:t+WINDOW]]
                        first=None
                        for _ in range(2):
                            env.set_state(snap)
                            other=[state(env.step(ids[keys[z]])[0][0],g["view"],native_features) for z in seq]
                            if first is not None:
                                check(other==first,"First input after switch failed to reproduce")
                            first=other
                        base["arms"][name]=metrics(s,first)
                        if b=="c":
                            base["press_applied"]="pressure" in first[0]["sticky"]
                            base["pressure_ticks"]=sum("pressure" in z["sticky"] for z in first)
            finally:
                env.close()
    result=dict(seed=seed,hashes=hashes,switches=len(offers),cases=cases)
    save(dest,result)
    return result


def totals(events,picks):
    c=Counter()
    waits=[]
    for e,arm in zip(events,picks,strict=True):
        v=e["arms"][arm]
        c.update(cases=1,changed=int(arm!="usual"),scored=int(v["scored"]),conceded=int(v["conceded"]))
        if v["regain"] is not None:
            waits.append(v["regain"]/10)
    return dict(c,secure_regains=len(waits),median_seconds_among_regains=median(waits) if waits else None)


def score(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(15)
    games=[read(OUT/group/p.name) for p in paths]
    events=[e for g in games for e in g["cases"]]
    cache=cached_player(paths[0].parent)
    def pick(e):
        if not e["menu"] or len(e["choices"])==1:
            return "usual"
        key=cache.choose(e["menu"],GUIDE)
        check(key in e["choices"],"Unlisted first action after switching")
        return e["choices"][key]
    try:
        with ThreadPoolExecutor(3) as pool:
            picks=list(pool.map(pick,events))
    finally:
        cache.db.close()
        for specialist in cache.specialists.values():
            specialist.db.close()
    result={arm:totals(events,[arm if arm in e["arms"] else "usual" for e in events]) for arm in ("usual","press","cover")}
    result["inkling"]=totals(events,picks)
    save(OUT/(group+"-choices.json"),picks)
    save(OUT/(group+"-result.json"),dict(matches=len(paths),switches=sum(g["switches"] for g in games),
        verified_transfers=sum(bool(e["menu"]) for e in events),pressure_inputs_verified=sum(e.get("press_applied",False) for e in events),
        attempted_pressure_checks=sum("press_applied" in e for e in events),arms=result))
    print(group,result,flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(study(POLICY)/"design.json"),
        method="Use every experimental switch actually made by the frozen handover player in its full games. "
               "Replay the whole match and verify its ending, then restore the first native input after switching. "
               "Offer the ordinary input, pressure if available, and a movement toward the shooting lane when a "
               "different outfielder is controlled and the original rival still possesses the ball. Verify pressure "
               "on the following observation using the native pressure-enabled control set. Change only that first "
               "button and replay the next five seconds with the remaining recorded inputs. The original player "
               "cannot request release pressure, so measure how long the press stays held in the replay. Include "
               "unchanged and unsuccessful switches with complete follow-up."))
    groups=fixtures()
    for group in ("public","archived"):
        if group=="archived":
            first=study(POLICY)/"scorecard.json"
            while not first.exists():
                sleep(15)
            if not read(first)["passed"]:
                break
        if sys.argv[1:]==["score"]:
            score(group,groups[group])
        else:
            (OUT/group).mkdir(exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                list(pool.map(inspect,[(group,p) for p in groups[group]]))


if __name__=="__main__":
    main()
