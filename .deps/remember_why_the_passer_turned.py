"""Test whether reminding Inkling of a deferred pass helps finish its first touch under pressure."""
from collections import Counter
from functools import lru_cache
import json
from math import dist
from pathlib import Path
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from hard_evals import CACHE, check, read, signature, verified_game
from identify_vulnerable_outlet_passes import OUT as RISK, observations
from fit_clean_win_value import probability
from match_store import save
from outlet_pass_intent import pair
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import fixtures
from replay_the_way_out_of_an_own_half_turnover import NAMES, OUT as BRANCHES, grade
from sampling_protocol import MENU_SUFFIX, defense_sampler, policy_id
from short_pass_projection import UNIT
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player
from test_kicks_while_running_at_our_goal import after_loss, decide, defend, defend_cross


OUT = BRANCHES/"first-touch-reminder"
SYSTEM = ("You control @. Your goal is on the left. You turned because a pass in your own half looked unsafe. "
          "Judge the new passing lane after the touch. Continue the turn if the opponent can still take the ball. "
          "Release it if a teammate can keep it or you are about to be tackled. Choose one shown button."+MENU_SUFFIX)


def reminder(rows,i,start,turn,usual,head):
    s = rows[i]["state"]
    first = rows[start]["state"]
    n = first["active"]
    if (i-start>6 or s["mode"]!="normal" or s["score"]!=first["score"] or
        s["active"]!=n or s["possession"]!=[0,n] or s["ball"][0]>=0):
        return None,False
    if usual not in NAMES:
        keep = usual not in ("s","x") and (usual not in UNIT or usual==turn)
        return None,keep
    x = observations(rows,i,usual)
    if x is None:
        return None,False
    risk = float(probability(x,head["model"]))
    # Repeated requests were excluded from model training. Only show this estimate while no new kick has been requested.
    if risk<head["cut"]:
        return None,False
    me = metres(s["ours"][n])
    gap = min(dist(me,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
    movement = KEY_TO_ACTION[turn].replace("_"," ")
    heading = KEY_TO_ACTION.get(held_key(s),"none").replace("_"," ")
    opts = {turn:f"continue moving {movement}", usual:NAMES[usual]}
    text = (f"@ #{n} still has the ball {(i-start)/10:.1f} s after choosing to move {movement}. Current held "
            f"direction {heading}. Moved {dist(me,metres(first['ours'][n])):.1f} m. Closest opponent {gap:.1f} m. "
            f"Estimated risk of losing the ball in our half before a teammate settles this pass {risk:.0%}. "
            +" | ".join(f"{k}={opts[k]}" for k in sorted(opts)))
    return pair(SYSTEM,text),True


def engine(path,group):
    from football_loop import state
    packet = BRANCHES/group/path.name.replace("match-","seed-")
    saved = read(packet)["records"]
    dest = OUT/group/packet.name
    turns = [r for r in saved if r["choices"]["valued"] in UNIT]
    if not turns:
        save(dest,dict(records=[]))
        return
    game = verified_game(path.parent,int(path.stem[6:]))
    fs = game["features"]
    rows = game["decisions"]
    checkpoint = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    head = read(RISK/"estimates.json")["passing"]
    results = []
    with sqlite3.connect(f"file:{CACHE}?mode=ro",uri=True) as db, simulator_slot():
        @lru_cache(maxsize=8192)
        def ask(system,text):
            pid = policy_id(defense_sampler(fs,system,checkpoint),system)
            hit = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(pid,text)).fetchone()
            if hit:
                return json.loads(hit[0])["key"]
            print(json.dumps([system,text]),flush=True)
            return json.loads(input())
        def choose(prompt):
            return ask(prompt[0]["content"],prompt[1]["content"])
        env,keys,ids = setup(game,path)
        try:
            cursor = 0
            raw = env.reset()[0]
            for e in turns:
                start = e["tick"]
                for r in rows[cursor:start]:
                    raw = env.step(ids[r["action"]])[0][0]
                cursor = start
                opening = rows[start]["state"]
                check(state(raw,12,fs)==opening,"Different beginning of the turn")
                snapshot = env.get_state()
                turn = e["choices"]["valued"]
                prior = e["arms"][turn]
                tape = prior["buttons"]
                history = rows[:start]
                live = dict(game,decisions=history)
                changed = False
                pending = True
                votes,buttons,future = [],[],[]
                for age,previous in enumerate(tape):
                    i = start+age
                    s = state(raw,12,fs)
                    row = dict(frame=i,state=s)
                    history.append(row)
                    key = decide(live,i,choose)
                    key = after_loss(live,i,defend_cross(live,i,key,choose),choose)
                    if "unranked_defender_options" in fs:
                        key = defend(live,i,key,choose)
                    if age==0:
                        check(key==e["choices"]["usual"],"Different starting policy")
                        key = turn
                    if not changed:
                        check(key==previous,"Different continuation before the reminder")
                    if age and pending:
                        prompt,pending = reminder(history,i,start,turn,key,head)
                        if prompt:
                            selected = choose(prompt)
                            check(selected in (key,turn),"Unlisted reminder input")
                            votes.append(dict(age=age,proposal=key,selected=selected,message=prompt[1]["content"]))
                            changed |= selected!=key
                            pending = selected==turn
                            key = selected
                    row.update(reply=key,action=keys[key])
                    buttons.append(key)
                    raw = env.step(ids[keys[key]])[0][0]
                    future.append(state(raw,12,fs))
                outcome = grade(future,opening)
                if not changed:
                    check(state_hash(future[-1])==prior["end"] and outcome==prior["outcomes"],"Different unchanged result")
                env.set_state(snapshot)
                for k,expected in zip(buttons,future,strict=True):
                    check(state(env.step(ids[keys[k]])[0][0],12,fs)==expected,"Reminder tape failed native replay")
                results.append(dict(seed=game["seed"],tick=start,votes=votes,changed=changed,
                                    usual=e["arms"][e["choices"]["usual"]]["outcomes"],turn=prior["outcomes"],
                                    remembered=outcome,buttons="".join(buttons),end=state_hash(future[-1])))
                env.set_state(snapshot)
                raw = env.unwrapped.observation()[0]
        finally:
            env.close()
    save(dest,dict(records=results))


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),model=signature(RISK/"estimates.json"),
        branches=signature(BRANCHES/"design.json"),system=SYSTEM,method="Include every scored-context turn in "
        "the two original sets of 8-second replays. If the same player still holds the ball and proposes a "
        "risky pass within six ticks of turning, show displacement, nearest opponent and current estimated risk. "
        "Inkling can pass on any tick. Stop once possession or the intended direction changes, or a pass is chosen. "
        "After any change use the live policy on every tick. Require changed buttons in both groups, fewer losses "
        "pooled, no more losses or goals against in either group, and no lower pooled controlled progress or goal "
        "difference than the original turn. This tests a timing reminder among eligible turns only."))
    reports = []
    for group in ("public","archived"):
        paths = fixtures()[group]
        cache = cached_player(paths[0].parent)
        try:
            seen = collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        expected = read(BRANCHES/"what-changes-at-the-ball"/(group+"-summary.json"))["cases"]
        check(len(seen)==expected,"Missed an original turn")
        totals = {k:Counter() for k in ("usual","turn","remembered")}
        for event in seen:
            for k in totals:
                totals[k].update(event[k])
        result=dict(cases=len(seen),offered=sum(bool(e["votes"]) for e in seen),
                    changed=sum(e["changed"] for e in seen),totals=totals)
        save(OUT/(group+"-scorecard.json"),result)
        print(group,result,flush=True)
        reports.append(result)
    delta = [{k:r["totals"]["remembered"][k]-r["totals"]["turn"][k] for k in ("loss","ga","gf","exit")} for r in reports]
    passes = (all(r["changed"] for r in reports) and all(v["loss"]<=0 and v["ga"]<=0 for v in delta)
              and sum(v["loss"] for v in delta)<0 and sum(v["exit"] for v in delta)>=0
              and sum(v["gf"]-v["ga"] for v in delta)>=0)
    save(OUT/"decision.json",dict(advance=passes))


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
