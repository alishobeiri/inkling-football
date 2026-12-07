"""Compare early and late clearance inputs on the same contested loose balls in native full matches."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demonstration_scout import messages
from evaluate_inkling import SCENARIO, simulator_slot
from football_loop import football, state
from ground_reception import situation
from match_store import save
from player_context import ACTION_KEYS
from sampling_protocol import policy_id

RUN = ROOT/"runs/tinker-imitation"
PAIR = RUN/"goal-tuned-pair-distillation"
OUT = PAIR/"ground-reception-timing"
HORIZON = 120
PLANS = ("base","early_shot","early_ground","early_loft","early_short","late_ground","late_short")
KICK = dict(early_shot="s",early_ground="l",early_loft="h",early_short="p",late_ground="l",late_short="p")


def play(seed):
    path = OUT/f"seed-{seed}.json"
    if path.exists():
        return
    cfg = json.loads((RUN/"scout-corrected-goal-search/features.json").read_text())
    frozen = json.loads((PAIR/"phase-context-search/ranked-responses.json").read_text())
    assert frozen["policy"] == policy_id((PAIR/"sampler-checkpoint.txt").read_text().strip(),frozen["system"])
    game = dict(view=12,features=cfg,system_prompt=frozen["system"])
    def choose(s,h):
        game["decisions"] = h+[dict(state=s)]
        return frozen["keys"][messages(game,len(h))[-1]["content"]]
    def step(s,h,k):
        batch,_,done,_ = env.step(ACTION_KEYS.index(k))
        hist = (h+[dict(state=s,reply=k)])[-4:]
        return state(batch[0],12,cfg),hist,done
    with simulator_slot():
        env = football.create_environment(env_name=SCENARIO, representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            s = state(env.reset()[0],12,cfg); hist = []; last = -HORIZON
            scores = []; cases = []
            for i in range(3001):
                scores.append(s["score"])
                cue = situation(s,hist[-1]["state"]) if hist and i-last>=HORIZON and i<3000-HORIZON else None
                if cue is not None:
                    snap = env.get_state(); n = s["active"]; outcomes = {}
                    for plan in PLANS:
                        env.set_state(snap); cur = s; h = hist.copy()
                        kick_tick = None; active = plan != "base"; first = None; received = None; escaped = False
                        for j in range(HORIZON):
                            side, owner = cur["possession"]
                            active &= j<10 and cur["mode"]=="normal" and cur["score"]==s["score"] and cur["active"]==n and (side==-1 or (side,owner)==(0,n))
                            override = None
                            if active and kick_tick is None and (plan.startswith("early") or (side,owner)==(0,n)):
                                override = KICK[plan]; kick_tick = j
                            elif active and kick_tick is not None and j==kick_tick+1:
                                override = (cue["short_aim"] if plan.endswith("short") else
                                            "6" if plan.endswith("ground") else cue["wide"])
                            cur,h,done = step(cur,h,override or choose(cur,h))
                            assert not done
                            if first is None and cur["possession"][0]!=-1:
                                first = cur["possession"]
                            if received is None and cur["possession"][0]==0:
                                received = j+1
                            if j<40 and cur["mode"]=="normal" and cur["ball"][0]>s["ball"][0]+.22:
                                escaped = True
                        outcomes[plan] = dict(score=cur["score"], recovered=received, kick_tick=kick_tick,
                                              first_possession=first, moved_upfield=escaped)
                    env.set_state(snap)
                    cases.append(dict(frame=i,score=s["score"],facts=cue["facts"],outcomes=outcomes));last=i
                s,hist,done = step(s,hist,choose(s,hist))
                assert done==(i==3000)
            assert all(c["outcomes"]["base"]["score"]==scores[c["frame"]+HORIZON] for c in cases)
        finally:
            env.close()
    save(path,dict(seed=seed,policy=frozen["policy"],score=s["score"],cases=cases))
    print(seed,len(cases),flush=True)


if __name__=="__main__":
    train=list(range(5701,5765));valid=list(range(5765,5797));OUT.mkdir(exist_ok=True)
    save(OUT/"design.json",dict(training=train,validation=valid,actions=PLANS,duration=HORIZON,
         selection="A low, unclaimed ball in our defensive third is closing to within 7.2m of @ under opponent pressure. Nonoverlapping windows.",
         continuation="Change at most the kick and following aim. The tuned hosted Inkling plays every remaining action. Compare native scores after 120 ticks."))
    order=[s for i,v in enumerate(valid) for s in (*train[2*i:2*i+2],v)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(play,order))
