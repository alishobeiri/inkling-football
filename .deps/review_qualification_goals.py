"""Reconstruct every conceded goal in the recorded medium qualification and add chapters."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from football_loop import football, state
from match_store import load_match, save
from phase_controls import keys_for, native_controls, options

RUN = ROOT / "runs/staged-reliability/medium/20261202T034851435247Z"
OUT = RUN / "goal-review"
# Observations keyed by the verified score-change frame.
NOTES = {
    (4,1508): ("The pass back inside", "Their #5 carries down the flank. #9 receives inside and runs toward goal."),
    (4,2079): ("A one-tick recovery", "Our #3 briefly wins possession. Their #9 gets it back and shoots from the middle."),
    (6,134): ("Two balls in from the wing", "Their #9 reaches the flank. #1 receives and sends the ball across the box."),
    (9,1426): ("A lost pass near the touchline", "Our #4 attempts a long pass. Their #1 wins it and finds #9 inside."),
    (9,1625): ("The byline and the cutback", "Their #3 carries wide. #1 receives near the byline and plays back into the box."),
    (18,657): ("Turnover after our free kick", "Our #6 receives centrally. Their #9 immediately takes possession and runs at goal."),
    (18,2096): ("The second runner", "Their #9 releases the ball from the wing. #7 sends it across the front of the box."),
    (20,2218): ("A counter after our shot", "The ball travels from their box to midfield. Their #10 carries through to shoot."),
    (20,2889): ("An unbroken pass inside", "Their #8 feeds #9 from wide. #9 carries toward the middle and shoots."),
}
if "--current" in sys.argv:
    RUN = RUN.parent / "20261202T075929313817Z"
    OUT = RUN / "goal-review"
    NOTES = {
        (1,761): ("A contested clearance", "Our #2 recovers and tries a loft. Their #7 takes it back and scores."),
        (1,1858): ("The pass inside", "Their #8 finds #1 wide. #2 receives the next pass inside and scores."),
        (3,1603): ("The carry from midfield", "Their #1 carries from midfield into shooting range."),
        (5,1780): ("A run after the free kick", "Their #10 and #7 link up. #9 carries from midfield to our box."),
        (5,2461): ("The free kick", "Their free kick starts about 26 metres from our goal."),
        (6,1594): ("Across the box", "Their #2 reaches the flank. The ball goes through #5 to #7 in the box."),
        (10,2268): ("A central receiver", "Their #3 finds #10 in a central shooting position."),
        (13,1053): ("The loft back to our keeper", "Our #2 collects near the touchline. His loft goes into our own net."),
        (13,2933): ("A late return pass", "Their #9 plays to #10 on the wing and gets the ball back inside."),
        (14,1720): ("Through the middle", "After their free kick, #9 receives centrally and carries toward goal."),
        (14,2502): ("The clearance toward goal", "Our #4 reaches the cross. The ball goes into our net before their next touch."),
        (20,1516): ("Possession lost after a throw", "Our #9 loses the ball. Their #5 and #9 attack from the turnover."),
    }
elif "--passing-checkpoint" in sys.argv:
    RUN = RUN.parent / "20261202T084640381936Z"
    OUT = RUN / "goal-review"
    NOTES = {
        (4,1338): ("The run from halfway", "Their #1 finds #2, who carries from midfield into shooting range."),
        (5,558): ("The central counterattack", "Their #9 receives near halfway and runs through the middle."),
        (10,2348): ("The corner", "Their #6 gets the ball near the centre of our box after the corner."),
        (12,713): ("The long carry", "Their #9 receives near halfway and carries to within ten metres of our goal."),
        (13,310): ("The short-lived recovery", "Our #5 briefly has the ball. Their #7 wins it back and finds #9."),
        (14,448): ("The free kick", "Their #9 receives centrally after the free kick and gets through."),
        (17,2495): ("Three attackers combine", "Their #9 wins the ball after our #4's clearance. #6 and #8 combine."),
        (20,1387): ("The pass into the box", "Their #8 finds #7 in our box after a passing move through midfield."),
        (20,1593): ("The second runner", "Their #5 finds #10, who carries toward goal."),
    }
elif "--goal-kick-landing" in sys.argv:
    RUN = RUN.parent / "20261202T211339396545Z"
    OUT = RUN / "goal-review"
    NOTES = {
        (6,2743): ("The outlet under pressure", "Their #8 wins the ball from our #4. Their #10 receives across the field and scores."),
        (10,705): ("A turnover in the middle", "Our #4 collects in front of the box. Their #9 takes it and shoots."),
        (14,1225): ("The keeper's clearance", "Our keeper collects the back pass. Their #9 closes as the keeper tries to clear."),
        (16,1480): ("The pass back inside", "Their #6 reaches the ball in our half and carries it into shooting range."),
        (18,1814): ("A long free kick", "Their #9 collects the dropping free kick, carries left of centre and scores."),
    }
WHITE = (240,244,242)
OURS = (213,193,65)
THEIRS = (124,144,252)
FRAME_RATE = 20
SCALE = np.array([54.4,83.6])


def label(im, txt, x, y, size=.62, color=WHITE, weight=1):
    cv2.putText(im, txt, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def diagram(im, s, trail):
    # Display our half with our goal on the left. Include the full pitch width.
    def pt(xy):
        x,y = xy
        return round(866+(x+55)*5.42),round(273+y*5.42)
    green = (54,76,53)
    cv2.rectangle(im,pt((-55,-36)),pt((2,36)),green,-1)
    for a,b in [((-55,-35), (0,35)),((-55,-20.16),(-38.5,20.16)),((-55,-9.16),(-49.5,9.16))]:
        cv2.rectangle(im,pt(a),pt(b),(125,148,126),1,cv2.LINE_AA)
    cv2.line(im,pt((-55,-3.7)),pt((-55,3.7)),WHITE,3)
    for side,col in (("ours",OURS),("theirs",THEIRS)):
        for n,(p,on) in enumerate(zip(s[side],s[side+"_active"])):
            pos = np.asarray(p)*SCALE
            if not on or pos[0]>1 or abs(pos[1])>36: continue
            xy = pt(pos)
            cv2.circle(im,xy,4,col,-1,cv2.LINE_AA)
            if side=="ours" and n==s["active"]: cv2.circle(im,xy,10,WHITE,2,cv2.LINE_AA)
    line = [pt(p) for p in trail]
    if len(line)>1:
        for p,q in zip(line,line[1:]):
            ok,a,b=cv2.clipLine((863,75,314,395),p,q)
            if ok: cv2.line(im,a,b,WHITE,1,cv2.LINE_AA)
    if line and 863<=line[-1][0]<=1176 and 75<=line[-1][1]<=469:
        cv2.circle(im,line[-1],4,WHITE,-1,cv2.LINE_AA)


def compose(frame, s, trail, info, tick, n):
    im=np.full((604,1200,3),(29,34,32),np.uint8)
    label(im,f"{n:02d} / {len(NOTES):02d}    {info['title']}",16,36,.88,weight=2)
    label(im,f"Match {info['match']}   |   Medium 11v11",918,33,.58)
    field = cv2.cvtColor(frame[72:,:,:],cv2.COLOR_RGB2BGR)
    im[59:465,12:845] = cv2.resize(field,(833,406),interpolation=cv2.INTER_AREA)
    diagram(im,s,trail)
    label(im,"Our half",871,62,.52);label(im,"Our goal on left",1031,62,.52)
    label(im,"Inkling",871,492,.50,OURS);label(im,"CPU",951,492,.50,THEIRS)
    label(im,"Ring = controlled player",871,518,.50)
    clock=round(tick*90*60/3000)
    label(im,f"{clock//60:02d}:{clock%60:02d}    Inkling {s['score'][0]} - {s['score'][1]} CPU",16,505,.77,weight=2)
    label(im,f"Controlled #{s['active']}",506,504,.65)
    label(im,info["note"],16,569,.69)
    return im


def main():
    OUT.mkdir(exist_ok=True)
    frozen=json.loads((RUN/"frozen.json").read_text())
    result=json.loads((RUN/"result.json").read_text())
    assert len(frozen["seeds"])==len(result["scores"])==20
    audited=[json.loads(line) for line in (RUN/"native-replay-audit.txt").read_text().splitlines()]
    assert {r["seed"]:r["score"] for r in audited if r["verified_decisions"]==3001}==dict(zip(frozen["seeds"],result["scores"]))
    count=frames=0;events=[]
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        tmp=Path(temp)
        cmd=["ffmpeg","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s","1200x604",
             "-r",str(FRAME_RATE),"-i","pipe:0","-an","-c:v","libx264","-preset","veryfast",
             "-threads","3","-crf","20","-pix_fmt","yuv420p",str(tmp/"reel.mp4")]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder, encoder.stdin as sink:
            for match,(seed,score) in enumerate(zip(frozen["seeds"],result["scores"]),1):
                if not score[1]:continue
                game=load_match(RUN/f"match-{seed}.json");rows=game["decisions"]
                assert game["finished"] and game["frames"]==len(rows)==3001 and game["score"]==score
                ss=[r["state"] for r in rows]+[game["final_state"]]
                goals=[i for i in range(1,len(ss)) if ss[i]["score"][1]>ss[i-1]["score"][1]]
                assert len(goals)==score[1]
                cfg=game["features"];opts=options(cfg)
                name,idx,_=native_controls(*opts)
                buttons={k:idx[a] for k,a in keys_for(*opts).items()}
                setup=dict(env_name=frozen["source_settings"]["scenario"],representation="raw",other_config_options=dict(
                    game_engine_random_seed=seed,episode_number=seed%2,action_set=name,render_resolution_x=960,render_resolution_y=540))
                env=football.create_environment(**setup);cam=None
                try:
                    env.reset()
                    cam=football.create_environment(**setup,render=True);cam.reset()
                    goal_idx=0
                    for t,row in enumerate(rows):
                        s=ss[t];raw=env.unwrapped.observation()[0]
                        assert state(raw,game["view"],cfg)==s,(match,t)
                        end=goals[goal_idx] if goal_idx<len(goals) else -1
                        in_clip=end>=0 and end-120<=t<=end
                        if in_clip:
                            if t==max(0,end-120):
                                title,note=NOTES[(match,end)]
                                info=dict(match=match,seed=seed,tick=end,clock_seconds=round(end*1.8),
                                    after=ss[end]["score"],before=ss[end-1]["score"],title=title,note=note,
                                    video_start=frames/FRAME_RATE)
                                count+=1;trail=[]
                                cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array")
                            view=cam.unwrapped.observation()[0]
                            if state(view,game["view"],cfg)!=s:
                                cam.set_state(env.get_state());cam.disable_render();cam.render("rgb_array")
                                view=cam.unwrapped.observation()[0]
                            assert state(view,game["view"],cfg)==s
                            if t==end and abs(s["ball"][0])<.01:
                                # Some score frames already show both teams back at the centre spot.
                                # Keep the last attacking pose on screen and print the verified score.
                                pose=dict(ss[t-1],score=s["score"]);img=previous_frame
                            else:
                                pose=s;img=view["frame"];trail=(trail+[np.asarray(s["ball"][:2])*SCALE])[-15:]
                            im=compose(img,pose,trail,info,t,count)
                            copies=FRAME_RATE if t==end else 4 if end-t<=15 else 2
                            sink.write(im.tobytes()*copies);frames+=copies
                            if t==end:
                                info["video_end"]=frames/FRAME_RATE;events.append(info);goal_idx+=1
                                print(f"Verified {count}/{len(NOTES)}: match {match}, minute {end*.03:.1f}",flush=True)
                            previous_frame=view["frame"].copy()
                        key=buttons[row["reply"]];env.step(key)
                        if in_clip:cam.step(key)
                    assert state(env.unwrapped.observation()[0],game["view"],cfg)==game["final_state"]
                finally:
                    if cam:cam.close()
                    env.close()
        assert encoder.returncode==0 and count==result["goals_against"]==len(NOTES)
        chapters=[";FFMETADATA1"]
        for n,e in enumerate(events,1):
            chapters += ["[CHAPTER]","TIMEBASE=1/1000",f"START={round(1000*e['video_start'])}",
                         f"END={round(1000*e['video_end'])}",f"title={n}. {e['title']}"]
        meta=tmp/"chapters.txt";meta.write_text("\n".join(chapters)+"\n")
        dest=tmp/"review.mp4"
        subprocess.run(["ffmpeg","-loglevel","error","-i",str(tmp/"reel.mp4"),"-i",str(meta),
                        "-map","0:v","-map_metadata","1","-map_chapters","1","-c","copy","-movflags","+faststart",str(dest)],check=True)
        dest.replace(OUT/"medium-goals-conceded.mp4")
    save(OUT/"goals.json",dict(run=RUN.name,frames=frames,rate=FRAME_RATE,events=events))


if __name__=="__main__":
    main()
