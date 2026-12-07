"""Compare first-touch distributions after outfield regains in the defensive third."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demonstration_context import measurements
from demonstration_scout import weights,scores
from evaluate_inkling import SCENARIO,simulator_slot
from football_loop import football,state
from match_store import save
from passing_targets import held_key
from player_context import ACTION_KEYS
from tactical_context import xy

ROOT_RUN=ROOT/"runs/tinker-imitation"
BASE=ROOT_RUN/"scout-corrected-goal-search"
OUT=ROOT_RUN/"clearance-replays"
PLAYS=("base","short","through","loft","shot","turn_wide_loft","turn_upfield_through")
KICK_AIM={"loft_then_wide":("h","wide"),"long_then_wide":("l","wide"),
          "short_then_wide":("p","wide"),"long_then_forward":("l","6"),"shot_then_wide":("s","wide")}
HORIZON=150


def simulate(job):
    seed,folder,plays=job
    path=folder/f"seed-{seed}.json"
    if path.exists():return
    cfg=json.loads((BASE/"features.json").read_text())
    info=cfg["demonstration_scout"]
    params=weights(info["path"],info["sha256"])
    def usual(s,h):
        return ACTION_KEYS[int(scores(measurements(s,h),params).argmax())]
    def step_history(h,s,k):
        return (h+[dict(state=dict(score=s["score"]),reply=k)])[-4:]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options={
            "game_engine_random_seed":seed,"episode_number":seed%2,"action_set":"default",
            "render_resolution_x":960,"render_resolution_y":540})
        try:
            raw=env.reset()[0];hist=[];prev=None;records=[];sequence=[];last=-200
            for tick in range(3001):
                s=state(raw,12,cfg);sequence.append(s["score"])
                bx,by=xy(s["ball"]);n=s["active"];side,owner=s["possession"]
                if (n and side==0 and owner==n and prev!=[0,n] and s["mode"]=="normal" and bx<-.42
                        and tick-last>=75 and tick<3000-HORIZON and len(records)<8):
                    f=measurements(s,hist)
                    facts=dict(ball_x=bx,width=abs(by),marker=f["nearest defender distance"],
                               goal_lane=f["goalward lane clearance"],outlet_gap=f["receiver lane clearance"],
                               backward_held=held_key(s) in ("1","4","7"),keeper_line=f["our keeper off line"])
                    snap=env.get_state();options={}
                    wide="9" if by<0 else "3"
                    for play in plays:
                        env.set_state(snap)
                        cur=s;h=hist.copy();lost=False;opponent_first=None;ours_next=False
                        for j in range(HORIZON):
                            k=usual(cur,h)
                            if cur["possession"]!=[0,n] or cur["active"]!=n or cur["mode"]!="normal":
                                lost=True
                            if play in KICK_AIM:
                                kick,aim=KICK_AIM[play]
                                if j==0:
                                    k=kick
                                elif j==1 and cur["active"]==n and cur["mode"]=="normal" and cur["possession"][0]!=1:
                                    k=wide if aim=="wide" else aim
                            elif j<7 and not lost and play!="base":
                                if play.startswith("turn_"):
                                    aim,release=(wide,"h") if play=="turn_wide_loft" else ("6","l")
                                    k=aim if j<3 else release
                                else:
                                    k={"short":"p","through":"l","loft":"h","shot":"s"}[play]
                            h=step_history(h,cur,k)
                            batch,_,done,_=env.step(ACTION_KEYS.index(k));assert not done
                            cur=state(batch[0],12,cfg)
                            if opponent_first is None and cur["possession"][0]==1:
                                opponent_first=j+1
                            if not ours_next and opponent_first is None and cur["possession"][0]==0 and cur["possession"][1]!=n:
                                ours_next=True
                        options[play]=dict(score=cur["score"],opponent_touch=opponent_first,found_teammate=ours_next)
                    env.set_state(snap)
                    records.append(dict(frame=tick,score=s["score"],facts=facts,outcomes=options));last=tick
                native=usual(s,hist);hist=step_history(hist,s,native);prev=s["possession"]
                batch,_,done,_=env.step(ACTION_KEYS.index(native));raw=batch[0];assert done==(tick==3000)
            assert all(r["outcomes"]["base"]["score"]==sequence[r["frame"]+HORIZON] for r in records)
        finally:env.close()
    save(path,dict(seed=seed,score=list(map(int,raw["score"])),cases=records))
    print(seed,len(records),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kick-aim",action="store_true",help="Compare the native kick-then-direction combinations on separate seeds")
    args=parser.parse_args()
    if args.kick_aim:
        folder=ROOT_RUN/"kick-then-aim-replays"
        plays=("base","turn_wide_loft",*KICK_AIM)
        train=list(range(4601,4649));validation=list(range(4649,4673))
    else:
        folder=OUT
        plays=PLAYS
        train=list(range(4001,4065));validation=list(range(4065,4089))
    folder.mkdir(exist_ok=True)
    save(folder/"design.json",dict(training=train,validation=validation,actions=plays,horizon=HORIZON,
         selection="First controlled outfield touch after a regain or reception in the defensive third, independent of the later score.",
         continuation="Frozen goal-tuned demonstration scout in every branch. Both goal totals are measured."))
    jobs=[]
    for i,v in enumerate(validation):
        jobs.extend(train[i*len(train)//len(validation):(i+1)*len(train)//len(validation)])
        jobs.append(v)
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(simulate,[(seed,folder,plays) for seed in jobs]))
