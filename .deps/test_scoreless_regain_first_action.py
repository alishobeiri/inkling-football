"""Compare a carry and an aimed ground pass at the first pressured scoreless regain offering both."""
from collections import Counter
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from hard_evals import TRIALS, check, identity, read, signature
from hard_regain_evals import sequence
from match_store import save
from pass_release_routes import route
from passing_targets import held_key
from player_context import KEY_TO_ACTION
from replay_hard_game_choices import measures
from replay_outlet_options_on_fresh_games import replay_menus
from sampling_protocol import BALANCED_SUFFIX
from short_pass_projection import UNIT, projected
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player


STUDY = TRIALS/"defender-trailing-ball-v1"
OUT = STUDY/"scoreless-first-touch-outlet"
SYSTEM = ("You control @ and attack right. You just won the ball in your own half under pressure. "
          "Choose the first touch. Can you carry clear of the challenge, or can a teammate take the ball "
          "under control? Allow for how long a pass takes to leave your foot." + BALANCED_SUFFIX)


def offer(s, key):
    head = held_key(s)
    n = s["active"]
    if not n or key not in UNIT or head not in UNIT:
        return
    me = metres(s["ours"][n])
    rivals = [j for j,on in enumerate(s["theirs_active"]) if on]
    nearest = min(rivals, key=lambda j: dist(me, metres(s["theirs"][j])))
    gap = dist(me, metres(s["theirs"][nearest]))
    if gap > 4:
        return
    outlet = route(s, head, "p")
    if not outlet or not outlet["shirt"] or outlet["offside"]:
        return
    target = metres(s["ours"][outlet["shirt"]])
    if target[0] < -46.4 and abs(target[1]) < 7:
        return
    exit_point = tuple(x + 2*u for x,u in zip(me, UNIT[key]))
    exit_gap = min(dist(exit_point, projected(s, "theirs", j, 4)) for j in rivals)
    text = (f"0-0. @ #{n} just recovered the ball {me[0]+54.4:.0f} m from our goal line. "
            f"Opponent #{nearest} is {gap:.1f} m away. Current aim {KEY_TO_ACTION[head].replace('_',' ')}. "
            f"{key}=carry {KEY_TO_ACTION[key].replace('_',' ')}. A point 2 m along that run has about "
            f"{exit_gap:.1f} m of space from the projected defenders in 0.4 s | "
            f"p=short pass on the present aim, likely #{outlet['shirt']} ({outlet['role']}), "
            f"{outlet['gain']:+.0f} m upfield. Estimated clearance {outlet['lane']:.1f} m along "
            f"the route and {outlet['room']:.1f} m at the receiver")
    return text, dict(options=[key,"p"], comparison_prompts={"hosted":(SYSTEM,text)})


def cases(game):
    last_team = None
    last_theirs = None
    for t,row in enumerate(game["decisions"][:-79]):
        s = row["state"]
        if s["score"] != [0,0]:
            break
        if s["mode"] != "normal":
            last_team = None
            continue
        team,shirt = s["possession"]
        if team < 0:
            continue
        if team == 0 and last_team == 1 and t-last_theirs <= 40 and s["ball"][0] < 0 and s["active"] == shirt:
            menu = offer(s,row["reply"])
            if menu:
                text,tag = menu
                yield t, "first controlled regain", text, text, tag
                return
        if team == 1:
            last_theirs = t
        last_team = team


def outcomes(future, start):
    r = sequence([start,*future], 0)
    loss = r["lost"]
    return dict(**measures(future,start), lost_1s=loss is not None and loss<=10,
                lost_3s=loss is not None and loss<=30,
                secure_outlet_3s=r["secure_outlet"] is not None and r["secure_outlet"]<=30,
                controlled_exit_8s=r["exit"] is not None)


def main():
    OUT.mkdir(exist_ok=True)
    scores = STUDY/"regain-sequences/current"
    files = {k:[Path(m["trace"]) for m in read(scores/(k+".json"))] for k in ("public","archived")}
    frozen_json(OUT/"design.json", dict(fixtures={k:[str(p) for p in v] for k,v in files.items()},
        system=SYSTEM, evaluator=signature(Path(__file__)), regain_metrics=signature(Path(sequence.__code__.co_filename)),
        profile=identity(STUDY/"players/current"),
        method="Evaluate the first eligible nil-nil regain per archived fixture. The decision sees current and "
        "prior observations only. Replay both native buttons for eight seconds with the usual hosted policy "
        "reacting thereafter. Require at least five changed decisions, fewer losses within three seconds, "
        "no fewer secure outlets or controlled exits and no worse goals for or against on each set."))
    summary = {}
    for name,paths in files.items():
        cache = cached_player(paths[0].parent)
        try:
            records = collect(paths,name,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():
                c.db.close()
        check(len({r["seed"] for r in records}) == len(records), "Duplicated fixture")
        groups = {}
        for label in ("usual","low_pass","hosted"):
            c = Counter()
            for r in records:
                k = r["choices"][label]
                m = r["arms"][k]["outcomes"]
                c.update({key:int(m[key]) for key in ("lost_1s","lost_3s","secure_outlet_3s","controlled_exit_8s",
                                                       "goals_for","goals_against")})
                c["changed"] += k != r["choices"]["usual"]
            groups[label] = c
        a,b = groups["usual"],groups["hosted"]
        passed = (b["changed"]>=5 and b["lost_3s"]<a["lost_3s"] and b["goals_against"]<=a["goals_against"]
                  and all(b[k]>=a[k] for k in ("secure_outlet_3s","controlled_exit_8s","goals_for")))
        summary[name] = dict(fixtures=len(paths), situations=len(records), groups=groups, passed=passed)
        save(OUT/"results.json",summary)
        print(name,summary[name],flush=True)
    save(OUT/"decision.json",dict(advance=all(s["passed"] for s in summary.values())))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--engine"]:
        replay_menus(Path(sys.argv[2]),sys.argv[3],OUT,cases,(),outcomes,diagnostic_buttons={"low_pass":"p"})
    else:
        main()
