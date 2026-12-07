"""Verify goal attribution, trajectory and the following restart from the native replay."""
import json
from math import dist

import cv2
import numpy as np
from render_rebound_touch import BASE,CONTROLS,SCENARIO
from football_loop import football,state
from match_store import load_match,save
from player_context import ACTION_KEYS


if __name__=="__main__":
    archive=load_match(CONTROLS[0]/"match-7369.json");cfg=archive["features"]
    traces=json.loads((BASE/"recorded-clearance.json").read_text())
    setup=dict(env_name=SCENARIO,representation="raw",other_config_options=dict(
        game_engine_random_seed=7369,episode_number=1,action_set="default",render_resolution_x=960,render_resolution_y=540))
    env=football.create_environment(**setup);cam=None;report={}
    scale=np.array([54.4,83.6]);start=2575
    try:
        env.reset()
        for r in archive["decisions"][:start]:env.step(ACTION_KEYS.index(r["reply"]))
        initial=env.get_state()
        for name in ("usual","apex","landing"):
            env.set_state(initial)
            if name=="usual":
                cam=football.create_environment(**setup,render=True);cam.reset()
                cam.set_state(initial);cam.disable_render();cam.render("rgb_array")
            trace={r["tick"]:r for r in traces[name]["trace"]}
            frames=[]
            for t in range(start,2591):
                raw=env.unwrapped.observation()[0];s=state(raw,12,cfg);r=trace[t]
                assert all(s[k]==r[k] for k in ("score","ball","possession"))
                b=raw["ball"][:2]*scale;team=raw["left_team"]*scale;opp=raw["right_team"]*scale
                near=int(np.linalg.norm(opp-b,axis=1).argmin())
                frames.append(dict(tick=t,active=s["active"],owner=s["possession"],mode=s["mode"],score=s["score"],
                    ball=[*b.tolist(),float(raw["ball"][2])],shirt3=team[3].tolist(),nearest_opponent=near,
                    opponent_gap=dist(opp[near],b),defender_gap=dist(team[3],b),keeper_gap=dist(team[0],b)))
                k=ACTION_KEYS.index(r["reply"])
                env.step(k)
                if cam is not None:
                    v=cam.unwrapped.observation()[0]
                    if state(v,12,cfg)!=s:
                        # Refresh to the verified pre-action pose before capturing the banner.
                        raise ValueError(f"Spectator diverged at tick {t}")
                    if t==2586:cv2.imwrite(str(BASE/"scorer-banner.png"),cv2.cvtColor(v["frame"],cv2.COLOR_RGB2BGR))
                    cam.step(k)
            report[name]=frames
            if cam is not None:cam.close();cam=None
    finally:
        if cam is not None:cam.close()
        env.close()
    save(BASE/"touch-audit.json",report)
