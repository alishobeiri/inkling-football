"""Compare actual Inkling choices on the same risky pass before anyone has touched it."""
from collections import Counter
from math import dist
from pathlib import Path
from random import Random
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from fit_clean_win_value import probability
from hard_evals import check, read, signature
from identify_vulnerable_outlet_passes import BUTTONS, OUT as RISK, eligible, observations, outcome
from match_store import save
from offside_attempt import initial_request
from onside_passing import POWER, margin
from outlet_security import outcomes as settled
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import fixtures
from replay_hard_game_choices import HORIZON, measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT, projected, ranked_receivers
from shot_preparation import M, metres
from test_counterattack_outlet_context import cached_player
from wing_outlet_context import clearance


OUT = RISK/"eight-seconds-after-a-warning"
SYSTEM = ("You control @, attacking right. Choose an outlet in your own half. Check pressure on the ball, the "
          "passing lane and where a teammate could receive. You may turn away from pressure; recheck the pass "
          "after that touch. A high ball back toward our goal is risky. Choose one shown button." + MENU_SUFFIX)
NAMES = {"p":"short ground pass", "l":"long driven pass", "h":"lofted pass"}


def carrying_lane(s, ball):
    n = s["active"]
    vx, vy = metres(s["ours_direction"][n])
    ranked = []
    for k,(ux,uy) in UNIT.items():
        positions = [(ball[0]+vx+ux*d, ball[1]+vy+uy*d) for d in (1,2.5,4)]
        end = positions[-1]
        if abs(end[0]) > M-1 or abs(end[1]) > 34 or end[0] < -M+6 and abs(end[1]) < 8:
            continue
        gaps = [min(dist(point,projected(s,"theirs",j,t)) for j,on in enumerate(s["theirs_active"]) if on)
                for point,t in zip(positions,(2,4,6),strict=True)]
        rank = min(gaps)+.35*min(gaps[-1],8)+.12*(end[0]-ball[0])
        ranked.append((rank,k,gaps[-1]))
    return max(ranked) if ranked else None


def menu(rows,t,key,head):
    s = rows[t]["state"]
    if not eligible(s,key) or s["score"][1] or not initial_request(rows,t):
        return
    x = observations(rows,t,key)
    if x is None:
        return
    risk = float(probability(x,head["model"]))
    if risk < head["cut"]:
        return
    ball = metres(s["ball"])
    heading = held_key(s)
    n = s["active"]
    opponents = [projected(s,"theirs",j,4) for j,on in enumerate(s["theirs_active"]) if on]
    nearest = min(dist(ball,p) for p in opponents)
    labels = {}
    risks = {}
    alternatives = []
    for k in BUTTONS:
        if k != key and not heading:
            continue
        risk_k = risk if k == key else float(probability(observations(rows,t,k),head["model"]))
        label = NAMES[k]
        if heading:
            _,receiver,_ = ranked_receivers(s,heading,4,M*POWER[k])[0]
            target = projected(s,"ours",receiver,4)
            room = min(dist(target,p) for p in opponents)
            gap = clearance(ball,target,opponents)
            gain = target[0]-ball[0]
            if k != key and (margin(s,receiver) > -.4 or k != "p" and (not receiver or gain < 4)):
                continue
            label += f", #{receiver} on this heading, {gain:+.0f} m upfield, marker {room:.0f} m from receiver and {gap:.0f} m from lane"
        if k != key:
            if risk_k <= risk-.05:
                alternatives.append((risk_k,k,label))
        else:
            risks[k], labels[k] = risk_k,label
    if alternatives:
        best,k,label = min(alternatives)
        risks[k], labels[k] = best,label
    carry = carrying_lane(s,ball)
    if carry:
        _,k,gap = carry
        labels[k] = f"move {KEY_TO_ACTION[k].replace('_',' ')}, nearest projected marker {gap:.0f} m from the point 4 m ahead"
    if len(labels)<2:
        return
    intro = (f"@ #{n}{' (keeper)' if n==0 else ''}, {M+ball[0]:.0f} m from our goal line, "
             f"{max(0,35-abs(ball[1])):.0f} m from touchline. Closest projected rival {nearest:.0f} m. "
             f"Score {s['score'][0]}-{s['score'][1]}. ")
    order = sorted(labels)
    basic = intro+" | ".join(f"{k}={labels[k]}" for k in order)
    scored = intro+"Loss estimates are for the opponent winning possession in our half before a teammate settles the pass, within 4 s. "
    scored += " | ".join(f"{k}={labels[k]}"+(f", estimated loss {risks[k]:.0%}" if k in risks else "") for k in order)
    return basic,scored,dict(options=order)


def openings(g):
    rows = g["decisions"]
    cfg = read(RISK/"estimates.json")["passing"]
    events = []
    for t,r in enumerate(rows[:-HORIZON]):
        result = menu(rows,t,r["reply"],cfg)
        if result:
            events.append((t,"outlet",*result))
    Random(71039+g["seed"]).shuffle(events)
    selected = []
    for e in events:
        if all(abs(e[0]-v[0])>=HORIZON for v in selected):
            selected.append(e)
        if len(selected)==2:
            break
    return sorted(selected)


def grade(future,s):
    result,_ = outcome(s,future)
    common = measures(future,s)
    extra = settled(future,s)
    return dict(loss=result=="loss",receipt=result=="receipt",exit=extra["controlled_progress"],
                home_box=common["their_box_entry"],gf=common["goals_for"],ga=common["goals_against"])


def main():
    check(read(RISK/"decision.json")["test_actions"],"Turnover warning did not qualify")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),risk=signature(RISK/"estimates.json"),
        method="In 40+60 distinct development matches, sample up to two disjoint warned own-half passes per fixture "
        "while still keeping a clean sheet. Events depend on pre-button data only. Give Inkling the same legal "
        "options and same order with observed geometry alone or with loss estimates. Include a turn away from "
        "pressure, and an alternative pass only with five percentage points less estimated risk and an onside "
        "target. Allow no alternative aerial or long pass back towards goal. Both branches resume Inkling after "
        "one button. Replay each eight-second button tape and compare loss, teammate receipt, controlled progress "
        "and goals. Advance a version only with fewer pooled early losses, no extra losses or concessions in either "
        "group and preserved pooled goal difference and controlled progress. Share the eligible version with most "
        "concessions prevented, then fewer early losses, then more progress."))
    reports = {}
    for group in ("public","archived"):
        paths = fixtures()[group]
        cache = cached_player(paths[0].parent)
        try:
            cases = collect(paths,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        c = {k:Counter() for k in ("usual","basic","valued")}
        for e in cases:
            for k,v in c.items():
                chosen = e["choices"][k]
                v.update(e["arms"][chosen]["outcomes"])
                v.update(cases=1,changed=chosen!=e["choices"]["usual"])
        reports[group] = c
        save(OUT/(group+"-scorecard.json"),c)
        print(group,c,flush=True)
    def advance(k):
        deltas = [dict((m,v[k][m]-v["usual"][m]) for m in ("loss","ga","gf","exit")) for v in reports.values()]
        if (all(d["loss"]<=0 and d["ga"]<=0 for d in deltas) and sum(d["loss"] for d in deltas)<0
            and sum(d["gf"]-d["ga"] for d in deltas)>=0 and sum(d["exit"] for d in deltas)>=0):
            return tuple(sum(d[m] for d in deltas)*sign for m,sign in (("ga",-1),("loss",-1),("exit",1)))
    qualified = [(score,k) for k in ("basic","valued") if (score:=advance(k)) is not None]
    save(OUT/"decision.json",dict(selected=max(qualified)[1] if qualified else None))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,openings,(SYSTEM,SYSTEM),grade)
    else:
        main()
