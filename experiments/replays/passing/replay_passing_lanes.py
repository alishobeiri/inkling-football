"""Compare short, through and lofted passes from the identical pressured possession."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_scout import messages
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from passing_lanes import options
from player_context import ACTION_KEYS
from sampling_protocol import policy_id

BASE = ROOT/"runs/tinker-imitation/scout-corrected-goal-search"
PAIR = BASE.parent/"goal-tuned-pair-distillation"
OUT = PAIR/"pass-outcomes"
HORIZON = 150


def play(seed):
    path = OUT/f"seed-{seed}.json"
    if path.exists():
        return
    cfg = json.loads((BASE/"features.json").read_text())
    rank = json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert rank["policy"] == policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),rank["system"])
    game = dict(view=12,features=cfg,system_prompt=rank["system"])
    def usual(s,h):
        game["decisions"] = h+[dict(state=s)]
        return rank["keys"][messages(game,len(h))[-1]["content"]]
    def step(s,h,k):
        batch,_,done,_ = env.step(ACTION_KEYS.index(k))
        return state(batch[0],12,cfg),(h+[dict(state=dict(score=s["score"]),reply=k)])[-4:],done
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s = state(env.reset()[0],12,cfg)
            hist,series,cases = [],[],[]
            last = -HORIZON
            for tick in range(3001):
                series.append(s["score"])
                plans = options(s) if tick-last>=HORIZON and tick<3000-HORIZON else []
                if len(plans) >= 2:
                    snap = env.get_state()
                    outcomes = {}
                    for plan in [None,*plans]:
                        env.set_state(snap)
                        cur,h = s,hist.copy()
                        n = s["active"]
                        first,at = None,None
                        deep_turnover = False
                        possession = 0
                        for j in range(HORIZON):
                            if plan and j==0:
                                key = plan["kick"]
                            elif (plan and j==1 and cur["mode"]=="normal" and cur["active"]==n
                                  and cur["possession"][0]!=1 and cur["score"]==s["score"]):
                                key = plan["aim"]
                            else:
                                key = usual(cur,h)
                            cur,h,done = step(cur,h,key)
                            assert not done
                            if j<40 and first is None:
                                side,owner = cur["possession"]
                                if cur["mode"]!="normal" or cur["score"]!=s["score"]:
                                    first = "restart"
                                elif side==1:
                                    first = "opponent"
                                elif side==0 and owner!=n:
                                    first = owner
                                if first is not None:
                                    at = j+1
                            if j<60 and cur["mode"]=="normal":
                                possession += cur["possession"][0]==0
                                deep_turnover |= cur["possession"][0]==1 and cur["ball"][0]<-.50
                        outcomes[plan["kick"] if plan else "base"] = dict(
                            score=cur["score"],first=first,first_tick=at,
                            us_in_possession_ticks=possession,opponent_deep=deep_turnover)
                    env.set_state(snap)
                    cases.append(dict(frame=tick,score=s["score"],usual=usual(s,hist),plans=plans,outcomes=outcomes))
                    last=tick
                s,hist,done = step(s,hist,usual(s,hist))
                assert done==(tick==3000)
            assert all(c["outcomes"]["base"]["score"]==series[c["frame"]+HORIZON] for c in cases)
        finally:
            env.close()
    save(path,dict(seed=seed,score=s["score"],policy=rank["policy"],cases=cases))


if __name__=="__main__":
    train=list(range(6451,6515)); tune=list(range(6515,6531)); test=list(range(6531,6563))
    OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(train=train,tune=tune,test=test,horizon=HORIZON,actions=["base","p","l","h"],
        comparison="Normal play and directed passes from the same native state with an opponent within 7 m. "
        "Record first receipt, possession in the next six seconds, and both teams' goals in fifteen seconds. "
        "The tuned hosted Inkling plays every step after the kick and aim. Split by complete match."))
    order=sorted(train+tune+test,key=lambda s:((s-6451)/len(train) if s in train else
        (s-6515)/len(tune) if s in tune else (s-6531)/len(test)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(play,order))
