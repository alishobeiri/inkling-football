"""Cut two complete Inkling possessions from the archived native match tapes."""
import gzip
import json
import subprocess
import sys
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate_inkling import simulator_slot
from hard_evals import read, signature
from match_store import load_match
from phase_controls import keys_for, options
from render_conceded_reels import clock
from render_lead_pass_choice import track

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/hard-evals/defender-trailing-ball-v1/full-matches-reassess-duel-speed/native-trajectories"
OUT = ROOT / "runs/showcase"
CLIPS = (
    (481522575, 1794, 1803, 1924, "inkling-give-and-go-winner", "The give-and-go winner",
     [5, 8, 9, 7, 5, 7], [(1794, "Inkling win the ball deep in their own half"),
     (1809, "#5 finds #8 up the touchline"), (1818, "#8 plays inside to #9"),
     (1840, "#9 finds #7 near halfway"), (1854, "#7 lays it off to #5"),
     (1869, "#5 plays the return ball into space"), (1880, "#7 runs onto it and carries"),
     (1918, "#7 shoots"), (1924, "Goal for #7   |   Full time  2 - 1")]),
    (275456230, 2398, 2404, 2532, "inkling-recycle-and-release", "Back twice, then through",
     [6, 2, 1, 3, 9, 7], [(2398, "Inkling regain the ball near the touchline"),
     (2416, "#6 plays back to #2"), (2434, "#2 takes it back again to #1"),
     (2450, "#1 moves the ball inside to #3"), (2468, "#3 finds #9 between the lines"),
     (2486, "#9 sends #7 through"), (2501, "#7 carries into shooting range"),
     (2526, "#7 shoots"), (2532, "2 - 0 to Inkling   |   Full time  3 - 0")])
)


def put(frame, value, x, y, size, color, thickness=1):
    cv2.putText(frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def passing_frames(spec):
    seed,start,regain,goal,_,_,chain,_=spec
    with gzip.open(ARCHIVE/"archived"/f"match-{seed}.json.gz","rt") as source:
        replay=json.load(source)
    match,=(Path(p) for p in read(ARCHIVE/"design.json")["fixtures"]["archived"] if p.endswith(f"/match-{seed}.json"))
    assert replay["hashes"][0]==signature(match)
    contacts=[v for v in replay["touches"] if regain<=v["tick"]<=goal]
    assert all(c["team"]==0 for c in contacts)
    kicks=[v for v in contacts if v["kind"]==0 and v["action"] in (4,5,6,7,8)]
    assert len(kicks)==6 and kicks[-1]["action"]==8 and kicks[-1]["shirt"]==chain[-1]
    passes=[]
    for kick,(from_shirt,to_shirt) in zip(kicks[:-1],pairwise(chain),strict=True):
        receipt=next(c for c in contacts if c["ms"]>kick["ms"])
        assert (kick["shirt"],receipt["shirt"])==(from_shirt,to_shirt) and kick["action"] in (4,5,6)
        passes.append((kick["tick"],receipt["tick"]))
    # Each picture is the observation before the tick. A contact during t appears in picture t+1.
    for tick in range(start,goal+11):
        completed=sum(receipt<tick for _,receipt in passes)
        in_flight=any(release<tick<=receipt for release,receipt in passes)
        yield tuple(chain),completed,in_flight,tick>regain


@lru_cache(maxsize=48)
def credit_strip(chain=(),completed=0,in_flight=False,has_ball=False):
    bg=(29,32,22)
    white=(244,248,242)
    muted=(176,188,173)
    mint=(169,237,170)
    image=np.full((52,960,3),bg,dtype=np.uint8)
    cv2.line(image,(22,0),(938,0),(73,83,66),1,cv2.LINE_AA)
    put(image,"Tactical coaching",22,33,.57,muted)
    put(image,"Astra 6.2",188,34,.67,white,2)
    if chain:
        put(image,f"Passes  {completed}/5",421,34,.66,white,2)
        for j,shirt in enumerate(chain):
            x,y=601+64*j,26
            done=j<completed
            active=j==completed and has_ball
            fill=mint if active else (65,91,66) if done else (47,53,44)
            cv2.circle(image,(x,y),17,fill,-1,cv2.LINE_AA)
            cv2.circle(image,(x,y),17,mint if active else (130,159,128) if done else (90,102,86),1,cv2.LINE_AA)
            size,_=cv2.getTextSize(str(shirt),cv2.FONT_HERSHEY_SIMPLEX,.6,2)
            put(image,str(shirt),x-size[0]//2,y+size[1]//2,.6,bg if active else white,2)
            if j<len(chain)-1:
                color=mint if j<completed or j==completed and in_flight else (111,125,106)
                cv2.arrowedLine(image,(x+21,y),(x+43,y),color,2 if j==completed and in_flight else 1,
                                cv2.LINE_AA,tipLength=.25)
    return image.tobytes()


def probe_video(path):
    args=["ffprobe","-v","error","-select_streams","v:0","-count_frames","-show_entries",
          "stream=width,height,r_frame_rate,nb_read_frames","-of","json",str(path)]
    stream,=json.loads(subprocess.check_output(args))["streams"]
    assert stream["width"]==960 and stream["r_frame_rate"]=="30/1"
    return int(stream["nb_read_frames"]),stream["height"]


def credit_highlights(tmp):
    chapters=[[event for event in passing_frames(spec) for _ in range(3)] for spec in CLIPS]
    states=[event for chapter in chapters for event in chapter]
    for name in ("inkling-two-five-pass-goals","inkling-three-pass-goal"):
        source=OUT/(name+".mp4")
        frames,height=probe_video(source)
        combined=name=="inkling-two-five-pass-goals"
        chapter_starts=[0]
        if combined:
            assert frames==len(states)
            chapter_starts.append(len(chapters[0]))
        # The first 10 Hz camera image after each snapshot restore shows the reset formation.
        # Drop its three 30 fps frames after composing the strip to keep the receipts synchronized.
        cuts="+".join(f"between(n,{start},{start+2})" for start in chapter_starts)
        graph=f"[0:v][1:v]vstack=inputs=2:shortest=1,select='not({cuts})',setpts=N/(30*TB)[v]"
        kept=frames-3*len(chapter_starts)
        dest=tmp/(name+"-astra-credit.mp4")
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-i",str(source),"-f","rawvideo","-pix_fmt","bgr24",
             "-s","960x52","-r","30","-i","pipe:0","-filter_complex",graph,
             "-map","[v]","-map","0:a?","-map_metadata","-1","-c:v","libx264","-threads","2","-crf","17",
             "-pix_fmt","yuv420p","-c:a","copy","-movflags","+faststart",str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc, enc.stdin as sink:
            for i in range(frames):
                sink.write(credit_strip(*states[i]) if combined else credit_strip())
        assert enc.returncode==0 and probe_video(dest)==(kept,height+52)
        dest.replace(OUT/dest.name)
        if combined:
            for filename in ("inkling-five-pass-goals-numbered.mp4","inkling-five-pass-goals-trimmed.mp4"):
                numbered=tmp/filename
                numbered.hardlink_to(OUT/dest.name)
                numbered.replace(OUT/numbered.name)
        print(dest.name,kept,"frames",flush=True)


def export(spec, fixtures, tmp):
    seed, start, regain, goal, name, title, chain, captions = spec
    path, = (Path(p) for p in fixtures if p.endswith(f"/match-{seed}.json"))
    tape_path = ARCHIVE / "archived" / path.with_suffix(".json.gz").name
    with gzip.open(tape_path, "rt") as f:
        replay = json.load(f)
    assert replay["hashes"][0] == signature(path)
    assert read(path.parent / "settings.json")["scenario"] == "11_vs_11_hard_stochastic"
    states = replay["states"]
    contacts = [v for v in replay["touches"] if regain <= v["tick"] <= goal]
    assert all(v["team"] == 0 for v in contacts)
    kicks = [v for v in contacts if v["kind"] == 0 and v["action"] in (4, 5, 6, 7, 8)]
    assert len(kicks) == 6 and kicks[-1]["action"] == 8 and kicks[-1]["shirt"] == chain[-1]
    for kick, (passer, receiver) in zip(kicks[:-1], pairwise(chain), strict=True):
        after = next(v for v in contacts if v["ms"] > kick["ms"])
        assert kick["shirt"] == passer and after["shirt"] == receiver and kick["action"] in (4, 5, 6)
    assert states[goal]["score"] == [states[goal-1]["score"][0]+1, states[goal-1]["score"][1]]
    game = load_match(path)
    keys = keys_for(*options(game["features"]))
    rows = [dict(frame=t, state=states[t], action=keys[key]) for t, key in enumerate(replay["tape"][:goal+1])]
    with simulator_slot(interactive=True):
        views = track(None, {}, None, start, goal, alternative_rows=rows, size=(960, 540), path=path)
    dest = tmp / (name + ".mp4")
    rate = 10
    frame_count = (len(views) + rate) * 3
    cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-s", "960x642", "-r", str(rate), "-pix_fmt", "bgr24",
           "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-r", "30", "-crf", "17",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    bg, white, mint = (29, 32, 22), (246, 249, 247), (173, 235, 169)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc, enc.stdin as sink:
        for t, frame in enumerate(views, start):
            image = np.full((642, 960, 3), bg, dtype=np.uint8)
            image[:540] = frame
            gf, ga = states[t]["score"]
            cv2.rectangle(image, (147, 0), (468, 38), bg, -1)
            put(image, f"{clock(t)}    INK  {gf} - {ga}  CPU", 159, 26, .65, white, 2)
            put(image, title, 22, 580, .92, white, 2)
            put(image, "Inkling 2 Mini   /   Hard 11v11", 638, 577, .62, white)
            put(image, next(line for at, line in reversed(captions) if at <= t), 23, 622, .72, mint, 2)
            data = image.tobytes()
            sink.write(data)
            if t == goal:
                for _ in range(rate):
                    sink.write(data)
    assert enc.returncode == 0
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames,width,height,codec_name", "-of", "json", str(dest)])
    video, = json.loads(probe)["streams"]
    assert (int(video["nb_read_frames"]), video["width"], video["height"], video["codec_name"]) == (frame_count, 960, 642, "h264")
    dest.replace(OUT / dest.name)
    print(dest.name, replay["score"], chain, flush=True)


if __name__ == "__main__":
    fixtures = read(ARCHIVE / "design.json")["fixtures"]["archived"]
    with TemporaryDirectory(dir=OUT) as folder:
        if sys.argv[1:]==["--credits"]:
            credit_highlights(Path(folder))
        else:
            for spec in CLIPS:
                export(spec, fixtures, Path(folder))
