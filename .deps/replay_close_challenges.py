"""Compare tackle timing and staying upright at the same close challenge in native medium matches."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import hypot
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demonstration_scout import messages
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from match_store import save
from player_context import ACTION_KEYS
from sampling_protocol import policy_id
from tactical_context import direction, xy

SOURCE = ROOT / "runs/tinker-imitation/scout-corrected-goal-search"
PAIR = SOURCE.parent / "goal-tuned-pair-distillation"
OUT = PAIR / "close-challenges"
PLANS = ("base", "slide_now", "approach_then_slide", "stand_goal_side")
HORIZON = 180


def challenge(s):
    side, owner = s["possession"]
    n = s["active"]
    if side != 1 or owner <= 0 or n == 0 or s["mode"] != "normal" or s["ball"][0] > -.35:
        return None
    bx, by = xy(s["ball"])
    mx, my = xy(s["ours"][n])
    dx, dy = xy(s["ours_direction"][n])
    vx, vy = xy(s["theirs_direction"][owner])
    gap = hypot(mx-bx, my-by)
    if gap * 54.4 > 3.2:
        return None
    cover = [xy(p) for i,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if i not in (0,n) and on]
    return dict(gap=gap*54.4, goal_side=(bx-mx)*54.4, width=abs(by), ball_x=bx,
                closing=(gap-hypot(mx+dx-bx-vx,my+dy-by-vy))*54.4,
                cover=sum(x<bx and abs(y-by)<.22 for x,y in cover),
                goalward_speed=-vx*54.4, sprint="sprint" in s["sticky"])


def press_button(plan, cur, start, elapsed):
    if (cur["possession"] != start["possession"] or cur["active"] != start["active"]
            or cur["score"] != start["score"] or cur["mode"] != "normal" or elapsed >= 6):
        return None
    if plan == "slide_now":
        return "t" if elapsed == 0 else None
    if plan == "base":
        return None
    mx,my = xy(cur["ours"][cur["active"]])
    dx,dy = xy(cur["ours_direction"][cur["active"]])
    bx,by = xy(cur["ball"])
    vx,vy = xy(cur["theirs_direction"][cur["possession"][1]])
    tx,ty = bx+2*vx,by+2*vy
    if plan == "approach_then_slide":
        if elapsed and hypot(mx-bx,my-by)*54.4 < 1.75:
            return "t"
    else:
        # Close toward a point 1.15 m between the carrier and the centre of goal.
        norm = max(.001, hypot(tx+1,ty))
        tx -= .021*(tx+1)/norm
        ty -= .021*ty/norm
    return direction((tx,ty),(mx+dx,my+dy))


def play(seed):
    path = OUT / f"seed-{seed}.json"
    if path.exists():
        return
    cfg = json.loads((SOURCE/"features.json").read_text())
    rank = json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert rank["policy"] == policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),rank["system"])
    game = dict(view=12,features=cfg,system_prompt=rank["system"])
    def usual(cur, hist):
        game["decisions"] = hist+[dict(state=cur)]
        return rank["keys"][messages(game,len(hist))[-1]["content"]]
    def step(cur, hist, key):
        obs,_,done,_ = env.step(ACTION_KEYS.index(key))
        return state(obs[0],12,cfg),(hist+[dict(state=dict(score=cur["score"]),reply=key)])[-4:],done
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s = state(env.reset()[0],12,cfg)
            hist, cases, series = [], [], []
            last = -HORIZON
            for tick in range(3001):
                series.append(s["score"])
                facts = challenge(s) if tick-last >= HORIZON and tick < 3000-HORIZON else None
                if facts is not None:
                    snap = env.get_state()
                    outcomes = {}
                    for plan in PLANS:
                        env.set_state(snap)
                        cur, h = s, hist.copy()
                        ended = False
                        recovered = None
                        stoppages = set()
                        for j in range(HORIZON):
                            k = None if ended else press_button(plan,cur,s,j)
                            ended |= k is None or k == "t"
                            cur,h,done = step(cur,h,k or usual(cur,h))
                            assert not done
                            if recovered is None and cur["possession"][0] == 0:
                                recovered = j+1
                            if cur["mode"] in ("free_kick","penalty"):
                                stoppages.add(cur["mode"])
                        outcomes[plan] = dict(score=cur["score"],recovered=recovered,
                            active_players=sum(cur["ours_active"]),stoppages=sorted(stoppages))
                    env.set_state(snap)
                    cases.append(dict(frame=tick,score=s["score"],facts=facts,outcomes=outcomes))
                    last = tick
                s,hist,done = step(s,hist,usual(s,hist))
                assert done == (tick == 3000)
            assert all(c["outcomes"]["base"]["score"] == series[c["frame"]+HORIZON] for c in cases)
        finally:
            env.close()
    save(path,dict(seed=seed,score=s["score"],policy=rank["policy"],cases=cases))


if __name__ == "__main__":
    train = list(range(6301,6365))
    valid = list(range(6365,6397))
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(training=train,validation=valid,actions=PLANS,duration=HORIZON,
        selection="A controlled outfielder is within 3.2 m of the opposing carrier in our defensive part of the pitch. Separate windows by at least 18 seconds.",
        continuation="Compare the same starting native state, with up to six intervention inputs. The same tuned hosted Inkling chooses the remaining inputs in each branch."))
    order = [s for i,v in enumerate(valid) for s in (train[2*i],train[2*i+1],v)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(play,order))
