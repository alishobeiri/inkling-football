"""Check the first actual change in every paired match and follow that play to its outcome."""
from collections import Counter
import json
from pathlib import Path
import sys

from fit_shooting_lane import release
from goal_kick_landing import briefing as landing
from match_store import load_match,save
from shooting_lane import briefing as warning


def first_control(rows,i):
    start=rows[i]["state"]
    for t in range(i+1,min(i+65,len(rows))):
        s=rows[t]["state"]
        if s["mode"]!="normal" or s["score"]!=start["score"]:
            break
        if s["possession"][0]<0:
            continue
        side,n=s["possession"]
        secure=False
        owned_ticks=1
        for j in range(t+1,min(t+31,len(rows))):
            z=rows[j]["state"]
            if z["mode"]!="normal" or z["score"]!=s["score"] or z["possession"][0]==1-side:
                break
            owned_ticks=owned_ticks+1 if z["possession"][0]==side else 0
            if z["possession"][0]==side and (z["possession"][1]!=n or owned_ticks>=11):
                secure=True
                break
        return dict(side=side,shirt=n,ticks=t-i,secure=secure)
    return None


def outcome(rows,i,kind):
    first=None
    goal=None
    shot=None
    start=rows[i]["state"]
    for j in range(i+1,min(i+141,len(rows))):
        z=rows[j]["state"]
        if z["score"]!=start["score"]:
            goal="ours" if z["score"][0]>start["score"][0] else "theirs"
            return dict(first=first,shot=shot,goal=goal,goal_ticks=j-i)
        if first is None:
            if z["mode"]!="normal":
                first="stoppage"
            elif kind=="goal-kick" and z["possession"][0]>=0:
                first="ours" if z["possession"][0]==0 else "theirs"
            elif kind=="shot-warning" and z["possession"][0]==0:
                first="ours"
        if kind=="shot-warning" and first is None and shot is None and release(rows,j) is not None:
            shot=j-i
    return dict(first=first,shot=shot,goal=goal,goal_ticks=None)


def check(path,mode,kind):
    examples=[]
    stats=Counter()
    for p in sorted((path/mode).glob("match-*.json")):
        g=load_match(p)
        base=path/"original"/p.name
        if not base.is_file():
            continue
        orig=load_match(base)
        left,right=orig["decisions"],g["decisions"]
        stats["paired_matches"]+=1
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            assert a["state"]==b["state"]
            if a["reply"]==b["reply"]:
                continue
            cue=(landing if kind=="goal-kick" else warning)(g,i)
            assert cue and b["reply"] in cue[1]
            if b["reply"]=="c":
                assert "pressure" in right[i+1]["state"]["sticky"] or right[i+1]["state"]["mode"]!="normal"
            u,v=outcome(left,i,kind),outcome(right,i,kind)
            if kind=="goal-kick":
                for name,stream,r in (("baseline",left,u),("changed",right,v)):
                    r["first_control"]=first_control(stream,i)
                    ball=r["first_control"]
                    stats[name+"_secure_ours"]+=bool(ball and ball["side"]==0 and ball["secure"])
            examples.append(dict(seed=g["seed"],tick=i,shirt=b["state"]["active"],original=a["reply"],
                                 treatment=b["reply"],prompt=cue[0],baseline=u,changed=v))
            stats["matched_interventions"]+=1
            for name,r in (("baseline",u),("changed",v)):
                stats[name+"_our_first_possession"]+=r["first"]=="ours"
                stats[name+"_their_shot"]+=r["shot"] is not None
                stats[name+"_next_goal_ours"]+=r["goal"]=="ours"
                stats[name+"_next_goal_theirs"]+=r["goal"]=="theirs"
            break
    save(path/(mode+"-first-interventions.json"),dict(summary=stats,examples=examples))
    print(path.name,mode,stats,flush=True)


def render_restart(folder,mode):
    import subprocess
    import tempfile
    import numpy as np
    from evaluate_inkling import simulator_slot
    from render_switch_pressure import capture,text,WHITE,GOLD
    records=json.loads((folder/(mode+"-first-interventions.json")).read_text())["examples"]
    case=next(r for r in records if r["baseline"]["first"]=="theirs" and r["changed"]["first"]=="ours"
              and r["changed"]["first_control"]["secure"])
    seed,i=case["seed"],case["tick"]
    with simulator_slot(interactive=True):
        sequences=[capture(m,i,folder=folder,seed=seed,frames_after=60) for m in ("original",mode)]
    for seq,result in zip(sequences,(case["baseline"],case["changed"])):
        contact=result["first_control"]
        assert seq[4+contact["ticks"]][0]["possession"]==[contact["side"],contact["shirt"]]
    with tempfile.TemporaryDirectory(dir=folder) as work:
        path=Path(work)/"goal-kick.mp4"
        command=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1240x498","-r","20",
                 "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p",
                 "-movflags","+faststart",str(path)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder,encoder.stdin as sink:
            for j,pair in enumerate(zip(*sequences,strict=True)):
                board=np.full((498,1240,3),(28,34,29),np.uint8)
                text(board,"Competing for the goalkeeper's long kick",16,38,.90,WHITE,2)
                text(board,"Medium 11v11",1030,35,.67)
                for x,(s,key,frame),label,info in zip((14,627),pair,("Original defending","Read the projected landing"),
                                                     (case["baseline"],case["changed"]),strict=True):
                    text(board,label,x,82,.76,GOLD,2)
                    board[99:394,x:x+600]=frame
                    action=key.replace("_"," ").replace("top","up").replace("bottom","down")
                    text(board,f"Controlled #{s['active']}     Button: {action}",x,429,.67,WHITE,2)
                    side,shirt=s["possession"]
                    ball="Ball in flight" if side<0 else f"Our #{shirt} has the ball" if side==0 else f"Their #{shirt} has the ball"
                    text(board,ball,x,467,.66)
                special=(4,4+case["baseline"]["first_control"]["ticks"],4+case["changed"]["first_control"]["ticks"])
                sink.write(board.tobytes()*(20 if j in special else 3))
        if encoder.returncode:
            raise RuntimeError("Could not encode the goal-kick replay")
        path.replace(folder/"goal-kick-first-touch.mp4")
    print("Recorded",seed,i,flush=True)


if __name__=="__main__":
    if "--video" in sys.argv:
        render_restart(Path(sys.argv[1]),sys.argv[2])
    else:
        check(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
