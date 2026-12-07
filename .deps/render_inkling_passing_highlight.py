"""Make the shareable 3D highlight from the frozen player's verified Hard match."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT/"runs/hard-evals"
OUT = ROOT/"runs/showcase"
MATCH = TRIALS/"cover-at-first-box-disagreement-v1/showcase-match/match-690088759.json"
START, GOAL = 201,321


def main():
    from attribute_native_offside_touches import replay_touches
    from grade_keeper_outlets_before_contact import physical_log
    from hard_evals import check,signature,verified_game
    from match_store import save
    g = verified_game(MATCH.parent,690088759)
    rows = g["decisions"]
    check(g["score"]==[2,0] and rows[GOAL-1]["state"]["score"]==[1,0] and rows[GOAL]["state"]["score"]==[2,0],
          "Highlight differs from the verified scoreboard")
    touches = physical_log(replay_touches(MATCH,g,set(range(START,GOAL+1)),True))
    move = [t for t in touches if 220<=t["tick"]<=GOAL]
    check(all(not t["team"] for t in move),"An opposing touch interrupted the move")
    kicks = [t for t in move if t["kind"]==0 and t["action"] in (4,5,6,8)]
    check([(t["shirt"],t["action"],t["target"]) for t in kicks]==[(6,4,4),(4,4,10),(10,4,9),(9,8,None)],
          "Different native passes or shot")
    for k in kicks[:-1]:
        receiver = next(t for t in move if t["ms"]>k["ms"])
        check(receiver["shirt"]==k["target"] and receiver["team"]==0,"Different actual receiver")
    from render_lead_pass_choice import track
    from evaluate_inkling import simulator_slot
    with simulator_slot():
        frames = track(None,{},None,START,GOAL,path=MATCH,size=(960,540))
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        source = Path(tmp)/"frames.bgr"
        with source.open("wb") as f:
            for frame in frames:
                f.write(frame.tobytes())
        subprocess.run(["python3",__file__,"--encode",str(source)],check=True)
    save(OUT/"highlight-source.json",dict(match=str(MATCH.relative_to(ROOT)),match_sha256=signature(MATCH),
        first_frame=START,goal_frame=GOAL,final_score=g["score"],physical_kicks=kicks,frames_checked=len(frames)))


def encode(source):
    from PIL import Image, ImageDraw, ImageFont
    if source.stat().st_size != (GOAL-START+1)*960*540*3:
        raise ValueError("Incomplete highlight")
    dest = OUT/"inkling-three-pass-goal.mp4"
    tmp = dest.with_suffix(".partial.mp4")
    p = Path("/System/Library/Fonts/Supplemental")
    font = lambda size,bold=False: ImageFont.truetype(str(p/("Arial Bold.ttf" if bold else "Arial.ttf")),size)
    heading,sub,scorefont,small = font(29,True),font(22),font(20,True),font(19)
    ink,bg,accent,quiet = "#f6faf8","#101e20","#a2f5c4","#c2d3d1"
    captions = [(START,"Hard 11v11"),(213,"#7 breaks up the attack"),(222,"#6 collects the loose ball"),
        (225,"#6 plays short to #4"),(239,"#4 finds #10"),(251,"#10 puts #9 through"),
        (268,"#9 carries into space"),(313,"#9 shoots"),(321,"Goal   ·   Full time  2–0")]
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x644","-r","10",
           "-i","pipe:0","-an","-r","30","-c:v","libx264","-pix_fmt","yuv420p","-threads","2",
           "-crf","18","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder,encoder.stdin as sink,source.open("rb") as frames:
        for t in range(START,GOAL+1):
            canvas = Image.new("RGB",(960,644),bg)
            canvas.paste(Image.frombytes("RGB",(960,540),frames.read(960*540*3),"raw","BGR"),(0,0))
            d = ImageDraw.Draw(canvas)
            # Restoring a native spectator checkpoint can leave its scoreboard widget stale.
            d.rectangle((150,0,468,38),fill=bg)
            minute,second = divmod(round(5400*t/3000),60)
            gf = 1+int(t==GOAL)
            d.text((160,8),f"{minute:02}:{second:02}    INK  {gf} – 0  CPU",font=scorefont,fill=ink)
            d.text((23,551),"Inkling 2 Mini vs. Hard CPU",font=heading,fill=ink)
            d.text((936,560),"Google Research Football",font=small,fill=quiet,anchor="rt")
            caption = next(s for tick,s in reversed(captions) if tick<=t)
            d.text((24,596),caption,font=sub,fill=accent)
            for i,(shirt,when) in enumerate(((6,221),(4,232),(10,246),(9,264))):
                x = 741+55*i
                if i:
                    d.line((x-37,606,x-17,606),fill=accent if t>=when else "#405556",width=2)
                d.ellipse((x-16,590,x+16,622),fill=accent if t>=when else "#2e4141")
                d.text((x,606),str(shirt),font=small,fill=bg if t>=when else quiet,anchor="mm")
            data = canvas.tobytes()
            sink.write(data)
            if t==GOAL:
                for _ in range(14):
                    sink.write(data)
    if encoder.returncode:
        raise RuntimeError("Video encoding failed")
    tmp.replace(dest)
    print(dest,flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["--encode"]:
        encode(Path(sys.argv[2]))
    else:
        main()
