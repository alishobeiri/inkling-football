"""Replay a single ground-pass request in place of a loft from the identical Hard free kick."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import sleep

from audit_short_pass_aim import observer
from choose_the_ground_restart import GUIDE, opening
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from grade_free_kick_receivers import OUT as CENSUS, WINDOW, delivery
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check, read, signature, verified_game
from locate_first_goals_against_the_sprint_player import DELIBERATE
from match_store import save
from test_counterattack_outlet_context import cached_player
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


OUT = CENSUS/"ground-or-lob"
ARMS = {"usual":"h", "ground":"p", "idle":"5"}


def outcomes(start,future,touches):
    states = [start,*future]
    end = next((t for t,s in enumerate(states) if s["mode"]!="free_kick"),len(states))
    kick = next((e for e in touches if e["tick"] < end and e["kind"]==0 and e["action"] in DELIBERATE),None)
    r = dict(kick=None, target=None, secured=False, lost_before_secured=False, scored=future[-1]["score"][0]-start["score"][0],
             conceded=future[-1]["score"][1]-start["score"][1])
    if kick:
        check(kick["team"]==0 and kick["shirt"]==start["active"],"Different restart taker")
        z = delivery(states,touches,kick,len(future))
        r.update(kick=kick["action"], target=kick["target"], secured=z["secured"],
                 lost_before_secured=z["lost_before_secured"])
    return r


def replay(job):
    group,path = job
    source = trace_path(group,path)
    stamp = signature(source)
    dest = OUT/group/path.name
    if dest.is_file():
        check(read(dest)["source"]==stamp,"Free-kick source changed")
        return
    d = load(source)
    states,tape = d["states"],d["tape"]
    rows = [dict(state=s) for s in states]
    events = {}
    censored = 0
    for t, k in enumerate(tape):
        if states[t]["score"][1]:
            break
        e = opening(rows,t,k)
        if e and t+WINDOW<=len(tape):
            events[t] = dict(tick=t,arms={},**e)
        elif e:
            censored += 1
    if events:
        api = observer()
        from football_loop import state
        g = verified_game(path.parent,d["seed"])
        with simulator_slot(),TemporaryDirectory() as temp:
            env,keys,ids = setup(g,path)
            log = Path(temp)/"touches"
            try:
                raw = env.reset()[0]
                for t in range(max(events)+1):
                    if t in events:
                        check(state(raw,g["view"],g["features"])==states[t],"Different free-kick observation")
                        snap = env.get_state()
                        for arm,button in ARMS.items():
                            for repeat in range(1 if arm=="usual" else 2):
                                env.set_state(snap)
                                check(api.football_audit_open(bytes(log))==0,"Cannot observe receiver")
                                future = []
                                try:
                                    for i,k in enumerate((button,*tape[t+1:t+WINDOW])):
                                        api.football_audit_step(i)
                                        future.append(state(env.step(ids[keys[k]])[0][0],g["view"],g["features"]))
                                finally:
                                    api.football_audit_open(None)
                                contacts = physical_log(log.read_text().splitlines())
                                if arm=="usual":
                                    expected = [dict(e,tick=e["tick"]-t) for e in d["touches"] if t<=e["tick"]<t+WINDOW]
                                    check(future==states[t+1:t+WINDOW+1] and contacts==expected,"Usual kick differs")
                                if repeat:
                                    check(future==previous and contacts==old_contacts,"Free-kick fork did not repeat")
                                previous,old_contacts = future,contacts
                            events[t]["arms"][arm] = outcomes(states[t],future,contacts)
                        env.set_state(snap)
                    raw = env.step(ids[keys[tape[t]]])[0][0]
            finally:
                env.close()
    save(dest,dict(seed=d["seed"],source=stamp,censored=censored,events=list(events.values())))


def grade(group,paths):
    while not all((OUT/group/p.name).exists() for p in paths):
        sleep(5)
    games = [read(OUT/group/p.name) for p in paths]
    events = [dict(seed=g["seed"],**e) for g in games for e in g["events"]]
    cache = cached_player(paths[0].parent)
    try:
        with ThreadPoolExecutor(3) as pool:
            choices = list(pool.map(lambda e:cache.choose(e["menu"],GUIDE),events))
    finally:
        cache.db.close()
        for c in cache.specialists.values():
            c.db.close()
    changed = {e["seed"] for e,k in zip(events,choices,strict=True) if k=="p"}
    arms = {k:Counter() for k in (*ARMS,"inkling")}
    for e,k in zip(events,choices,strict=True):
        check(k in ("h","p"),"Unknown restart input")
        for label in arms:
            arm = ("ground" if k=="p" else "usual") if label=="inkling" else label
            a = e["arms"][arm]
            arms[label].update({z:a[z] for z in ("secured","lost_before_secured","scored","conceded")})
            arms[label].update(changed=int(arm!="usual"), kicked=int(a["kick"] is not None),
                actual_ground=int(a["kick"]==4), actual_lob=int(a["kick"]==6),
                anticipated_forward=int(a["target"]==e["forward"]), space_outlet=int(a["target"]==e["outlet"]))
    a,b = arms["usual"],arms["inkling"]
    passed = (len(changed)>=3 and b["kicked"]>=a["kicked"] and b["lost_before_secured"]<a["lost_before_secured"]
              and b["secured"]>=a["secured"] and b["scored"]>=a["scored"] and b["conceded"]<=a["conceded"])
    result = dict(matches=len(games),positions=len(events),changed_matches=len(changed),arms=arms,passed=passed,
                  censored=sum(g["censored"] for g in games))
    save(OUT/(group+"-choices.json"),[dict(seed=e["seed"],tick=e["tick"],key=k) for e,k in zip(events,choices,strict=True)])
    save(OUT/(group+"-result.json"),result)
    print(group,result,flush=True)
    return passed


def main():
    scoring = sys.argv[1:]==["score"]
    check(scoring or not sys.argv[1:],"Use native replay or score")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),coach=signature(Path(opening.__code__.co_filename)),
        census=signature(CENSUS/"design.json"),method="On our first free-kick tick with a loft requested, compare "
        "the usual lob, a ground pass and one idle input when an open nearby outlet and a more tightly marked "
        "forward teammate are visible. Follow the original inputs for twelve seconds from the first request. "
        "Verify the original trajectory and physical contacts and repeat both forks. Grade actual kicks, selected "
        "recipients, secure possession, first losses and goals. Require fewer first losses with no drop in kicks, "
        "secure receipts, goals for or defensive results in both groups before testing a full reacting policy."))
    passed = True
    for group,paths in read(TRACES/"design.json")["fixtures"].items():
        paths = [Path(p) for p in paths]
        if scoring:
            passed = grade(group,paths) and passed
        else:
            (OUT/group).mkdir(exist_ok=True)
            with ProcessPoolExecutor(2) as pool:
                list(pool.map(replay,[(group,p) for p in paths]))
    if scoring and passed:
        from compare_box_cover_on_the_sprint_player import compare
        from play_defensive_context_through_full_time import main as play,study
        for group,suffix in (("public",""),("archived","-archive")):
            key = "ground-restart"+suffix
            play(key)
            if not compare(group,"reassess-duel-speed"+suffix,key,"free_kick_choices") or not read(study(key)/"scorecard.json")["passed"]:
                break


if __name__=="__main__":
    main()
