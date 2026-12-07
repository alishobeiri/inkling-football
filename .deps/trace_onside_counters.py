"""Trace the two observed counterattacking concessions after pass redirection from the identical pitch state."""
from math import dist
from pathlib import Path
import json,sqlite3
from check_kick_release_aim import OUT
from compare_dribble_pursuit import CACHE
from football_loop import football,state
from kick_release_aim import decide as change,SYSTEM,forward_support
from match_store import load_match,save
from pass_review import decide as usual
from phase_controls import keys_for,native_controls,options
from sampling_protocol import policy_id
from tactical_context import xy,lane_gap

def one(r):
    e=r["event"];path=Path(e["path"]);g=load_match(path);i=e["tick"];fs=g["features"];rows=g["decisions"]
    cfg=dict(fs,kick_release_aim=dict(system=SYSTEM,rule="all"));cp=(path.parent/"sampler-checkpoint.txt").read_text().strip()
    name,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],representation="raw",
        other_config_options=dict(action_set=name,game_engine_random_seed=e["seed"],episode_number=e["seed"]%2,render_resolution_x=960,render_resolution_y=540))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    def sample(pair):
        system,text=pair[0]["content"],pair[1]["content"];v=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(cp,system),text)).fetchone()
        assert v is not None;return json.loads(v[0])["key"]
    try:
        raw=env.reset()[0]
        for q in rows[:i]:raw=env.step(ids[q["action"]])[0][0]
        s=state(raw,12,fs);assert s==rows[i]["state"];z=s
        hist=rows[:i].copy();transitions=[];prev=None;first_rival=None;our_ages=[];ever_regained=False
        for j in range(i,min(i+100,len(rows))):
            hist.append(dict(frame=j,state=z))
            k=(change if j==i else usual)(dict(g,features=cfg if j==i else fs,decisions=hist),j,sample)
            hist[-1].update(reply=k,action=keys[k])
            z=state(env.step(ids[keys[k]])[0][0],12,fs);side,num=z["possession"];age=j-i+1
            if z["mode"]=="normal" and side>=0:
                if side==1 and first_rival is None:first_rival=age
                if side==0 and first_rival is not None:ever_regained=True
                if side==0 and num!=s["active"]:our_ages.append(age)
                if prev!=(side,num):transitions.append(dict(ticks=age,team=side,shirt=num,x=round(z["ball"][0]*54.4,1)))
                prev=(side,num)
            if z["score"]!=s["score"]:break
        assert z["score"][1]>s["score"][1]
        m=e["mate"];pt=xy(s["ours"][m]);opponents=[xy(p) for p,on in zip(s["theirs"],s["theirs_active"]) if on]
        return dict(seed=e["seed"],level=e["level"],tick=i,pass_button=e["key"],ours=s["active"],chosen_support=m,
              ball_x_m=round(s["ball"][0]*54.4,1),support_x_m=round(s["ours"][m][0]*54.4,1),
              opening_space_m=round(min(dist(pt,q) for q in opponents)*54.4,1),opening_lane_m=round(lane_gap(xy(s["ball"]),pt,opponents)*54.4,1),
              forward=forward_support(s,m),opponent_control_after_s=first_rival/10 if first_rival else None,
              recovered_after_opponent=ever_regained,goal_after_s=age/10,original_first=r["outcomes"]["usual"]["first"],revised_first=r["outcomes"]["aim"]["first"],transitions=transitions)
    finally:env.close();db.close()
def run():
    events=[r for p in sorted(OUT.glob("release-fresh-*/seed-*.json")) for r in json.loads(p.read_text())["records"] if r["outcomes"]["aim"]["ga"]>r["outcomes"]["usual"]["ga"]]
    report=[one(r) for r in events]
    save(OUT/"offside-counterattacks.json",report);print(report,flush=True)
if __name__=="__main__":run()
