"""Render a verified passing move from a completed, frozen medium match."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_inkling import simulator_slot
from football_loop import football,state
from match_store import load_match,save
from phase_controls import keys_for,native_controls,options
from render_restart_drop import text,WHITE,GOLD


def pitch(im,s,trail):
    def point(xy):
        return round(860+(xy[0]+1)*174),round(112+(xy[1]+.42)*260)
    cv2.rectangle(im,point((-1,-.42)),point((1,.42)),(58,87,56),-1)
    for a,b in [((-1,-.42),(1,.42)),((-1,-.24),(-.7,.24)),((.7,-.24),(1,.24))]:
        cv2.rectangle(im,point(a),point(b),(173,190,171),1,cv2.LINE_AA)
    cv2.line(im,point((0,-.42)),point((0,.42)),(173,190,171),1)
    for team,col in (("ours",(102,202,242)),("theirs",(169,156,195))):
        for n,(p,on) in enumerate(zip(s[team],s[team+"_active"])):
            if on:
                cv2.circle(im,point(p),4,col,-1,cv2.LINE_AA)
                if team=="ours" and n==s["active"]:
                    cv2.circle(im,point(p),8,WHITE,1,cv2.LINE_AA)
    for p,q in zip(trail,trail[1:]):
        cv2.line(im,point(p),point(q),WHITE,1,cv2.LINE_AA)
    cv2.circle(im,point(s["ball"][:2]),3,WHITE,-1,cv2.LINE_AA)


def main():
    folder=Path(sys.argv[1]).resolve()
    interception="--interception" in sys.argv
    retreat="--retreat" in sys.argv
    return_pass="--return-pass" in sys.argv
    if return_pass:
        moves=json.loads((folder/"completed-return-passes.json").read_text())
        m=max(moves,key=lambda v:len({touch["shirt"] for touch in v["touches"]}))
        stem="return-pass-in-midfield"
        title="A give-and-go in midfield"
    elif retreat:
        review=json.loads((folder/"transition-audit.json").read_text())
        goals=review["interception"]["goals"]
        candidates=[g for g in goals if g["opening"] and g["opening"]["stable"]
                    and g["opening"]["away"] and g["opening"]["gap"]>=1]
        event=min(candidates,key=lambda g:g["tick"]-g["opening"]["tick"])
        opening=event["opening"]
        m=dict(seed=event["seed"],goal=event["tick"],tick=opening["tick"],shirt=opening["shirt"],
               distance=opening["gap"],movement=opening["movement"])
        stem="defender-first-steps"
        title="The first steps after losing the ball"
    elif interception:
        moves=json.loads((folder/"pass-interceptions.json").read_text())
        m=min((m for m in moves if m["goal"]),key=lambda c:c["goal"]-c["tick"])
        stem="interception-and-counter"
        title="Winning the ball in midfield"
    else:
        moves=json.loads((folder/"passing-goals.json").read_text())
        candidates=[m for m in moves if m["goal"]-m["tick"]<=150]
        m=max(candidates,key=lambda c:(len({v["shirt"] for v in c["touches"]}),len(c["touches"]),-c["goal"]+c["tick"]))
        stem="inside-passing-goal"
        title="From the wing to goal"
    g=load_match(folder/f"match-{m['seed']}.json")
    rows,fs=g["decisions"],g["features"]
    settings=json.loads((folder/"frozen.json").read_text())
    att=m.get("touches",[])
    start=max(0,m["tick"]-(12 if retreat else 6))
    goal=att[-1]["tick"]+5 if return_pass else m["goal"]
    score=rows[start]["state"]["score"]
    if return_pass:
        assert rows[goal]["state"]["score"]==score
        assert att[0]["shirt"]==att[2]["shirt"]!=att[1]["shirt"]
        assert all(rows[t["tick"]]["state"]["possession"]==[0,t["shirt"]] for t in att)
    else:
        assert rows[goal]["state"]["score"]==[score[0]+int(not retreat),score[1]+int(retreat)]
    names,index,_=native_controls(*options(fs))
    buttons={k:index[name] for k,name in keys_for(*options(fs)).items()}
    setup=dict(env_name=settings["source_settings"]["scenario"],representation="raw",other_config_options=dict(
        game_engine_random_seed=g["seed"],episode_number=g["seed"]%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
    out=folder/(stem+".mp4")
    with simulator_slot(interactive=True),tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/"clip.mp4"
        args=["ffmpeg","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s","1232x536","-r","20","-i","pipe:0","-an",
              "-c:v","libx264","-threads","2","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
        env=football.create_environment(**setup)
        cam=None
        try:
            obs=env.reset()[0]
            for row in rows[:start]:
                obs=env.step(buttons[row["reply"]])[0][0]
            cam=football.create_environment(**setup,render=True)
            cam.reset()
            cam.set_state(env.get_state())
            cam.disable_render()
            cam.render("rgb_array")
            trail=[]
            with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder,encoder.stdin as sink:
                for tick in range(start,goal+1):
                    s=state(obs,12,fs)
                    assert s==rows[tick]["state"]
                    view=cam.unwrapped.observation()[0]
                    if state(view,12,fs)!=s:
                        cam.set_state(env.get_state())
                        cam.disable_render()
                        cam.render("rgb_array")
                        view=cam.unwrapped.observation()[0]
                    assert state(view,12,fs)==s
                    im=np.full((536,1232,3),(28,34,29),np.uint8)
                    text(im,title,16,37,.98,WHITE,2)
                    text(im,"Medium 11v11",1004,34,.68)
                    image=cv2.resize(cv2.cvtColor(view["frame"][64:],cv2.COLOR_RGB2BGR),(822,403),interpolation=cv2.INTER_AREA)
                    im[58:461,15:837]=image
                    chain=[r["shirt"] for r in att if r["tick"]<=tick]
                    text(im,"Inkling attacks right",859,84,.67)
                    trail=(trail+[s["ball"][:2]])[-19:]
                    pitch(im,s,trail)
                    if retreat:
                        text(im,"At the turnover",860,371,.66,GOLD)
                        if tick<m["tick"]:
                            note="Our ball near our own goal"
                        elif tick<m["tick"]+3:
                            note=f"#{m['shirt']} starts {m['distance']:.0f} m away"
                        elif tick<goal:
                            note=f"First 0.3 s: {abs(m['movement']):.1f} m away"
                        else:
                            note="Opponent scores"
                    elif interception:
                        text(im,"The counterattack",860,371,.66,GOLD)
                        if tick<m["opening"]:note="Opponent in possession"
                        elif tick<m["end"]:note=f"#{m['shirt']} tracks the pass" if s["active"]==m["shirt"] else "Loose ball in midfield"
                        elif tick==goal:note="Goal for Inkling"
                        else:note=f"#{m['receiver']} won the ball"
                    elif return_pass:
                        text(im,"Passing sequence",860,371,.66,GOLD)
                        note=" > ".join(f"#{n}" for n in chain) if chain else "Building in midfield"
                    else:
                        text(im,"Passing sequence",860,371,.66,GOLD)
                        note=" > ".join(f"#{n}" for n in chain) if chain else "Building from the wing"
                    text(im,note,860,408,.53)
                    text(im,"Ring shows the controlled player",860,453,.52)
                    clock=round(tick*1.8)
                    text(im,f"{clock//60:02d}:{clock%60:02d}     Inkling {s['score'][0]} - {s['score'][1]} CPU",16,508,.85,WHITE,2)
                    play=f"Controlled #{s['active']}     "+rows[tick]["action"].replace("_"," ")
                    if tick==goal:
                        play="Return pass completed" if return_pass else "Goal for opponent" if retreat else "Goal for Inkling"
                    text(im,play,525,505,.64,GOLD)
                    repeats=28 if tick in (start,goal) else 20 if retreat and tick==m["tick"] else 5 if retreat else 2
                    sink.write(im.tobytes()*repeats)
                    if tick<goal:
                        key=buttons[rows[tick]["reply"]]
                        obs=env.step(key)[0][0]
                        cam.step(key)
            if encoder.returncode:
                raise RuntimeError("Match video encoding failed")
            dest.replace(out)
        finally:
            if cam:
                cam.close()
            env.close()
    save(folder/(stem+".json"),dict(match=settings["seeds"].index(m["seed"])+1,**m,final_score=g["score"]))
    print(out.name,m["seed"],m["tick"],goal,[a["shirt"] for a in att],flush=True)


if __name__=="__main__":
    main()
