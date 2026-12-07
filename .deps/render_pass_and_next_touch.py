"""Compare the original high ball and the central ground pass through both shots."""
import json
import subprocess
from math import dist

import cv2
import numpy as np

from compare_first_touch_exits import OUT as BRANCHES
from match_store import load_match
from player_context import messages_at
from render_conceded_reels import clock, write_text
from render_ground_outlet_shape import OUT, PATH, SEED
from render_lead_pass_choice import track
from shot_preparation import metres


def main():
    arms = ("lob", "inside")
    branch = {r["mode"]: r for r in json.loads((BRANCHES/"trial"/f"seed-{SEED}.json").read_text())["records"]}
    camera = json.loads((OUT/"defensive-outlet-camera-trace.json").read_text())
    saved = json.loads((OUT/"confirmation"/f"seed-{SEED}.json").read_text())["records"][0]
    game = load_match(PATH)
    preview = messages_at(game,520)[1]["content"]
    assert "h=lofted pass, 10–18 m forward" in preview
    lob = branch["lob"]
    pos = lambda tick: metres(game["decisions"][tick]["state"]["ball"])
    travelled = dist(pos(lob["kicks"][0]["tick"]),pos(lob["first"]["tick"]))
    start, end = 513, 577
    panels = []
    for arm, label in zip(arms, ("usual", "ground")):
        case = branch[arm]
        first, kick, shot = case["first"], case["kicks"][0], case["shots"][0]
        assert kick["target"] == first["shirt"] and first["team"] == 0
        assert shot["team"] == int(arm == "inside")
        rows = camera[label]["rows"]
        receipt = next(r["state"] for r in rows if r["frame"] == first["tick"])
        shirt = first["shirt"]
        gap = min(dist(metres(receipt["ours"][shirt]), metres(p)) for p,on in zip(receipt["theirs"], receipt["theirs_active"]) if on)
        finish = end if arm == "lob" else 554
        if arm == "lob":
            assert "".join(r["reply"] for r in game["decisions"][518:end]) == case["buttons"][:end-518]
        else:
            assert "".join(saved["actions"][518:finish]) == case["buttons"][:finish-518]
            assert next(r["frame"] for r in rows if r["frame"]>first["tick"] and r["state"]["possession"][0]==1)==538
        frames = track(PATH.parents[2], {"seed":SEED}, "usual", start, finish, rows)
        panels.append((case, gap, frames))
    dst = BRANCHES/"pass-and-next-touch.mp4"
    tmp = dst.with_suffix(".partial.mp4")
    args = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1304x500","-r","20",
            "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    count = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc, enc.stdin as pipe:
        for tick in range(start, end+1):
            im = np.full((500,1304,3),(28,34,28),np.uint8)
            write_text(im,"Playing out of our penalty area",11,32,.86)
            write_text(im,"Same starting position  |  Medium 11v11",840,29,.60)
            for column,(case,gap,frames),title in zip((8,656),panels,("Original lob","Central ground pass")):
                ground = column==656
                at = min(tick-start,len(frames)-1)
                im[75:435,column:column+640] = frames[at]
                cv2.rectangle(im,(column+98,76),(column+305,101),(31,38,30),cv2.FILLED)
                write_text(im,f"{clock(start+at)}    INK 1 - 0 CPU",column+102,95,.46)
                write_text(im,title,column,64,.71)
                kick, first, shot = case["kicks"][0],case["first"],case["shots"][0]
                if tick < 518: msg = "#6 is about to receive under pressure."
                elif tick <= kick["tick"]: msg = "#6 sets up the short pass." if ground else "#6 sets up the lob."
                elif tick < first["tick"]: msg = f"The ball is travelling toward #{first['shirt']}."
                elif ground and tick >= 552: msg = "Our goalkeeper saves the shot."
                elif tick > shot["tick"]: msg = "Their #8 shoots." if ground else "Our #9 shoots."
                elif ground and tick >= 538: msg = "Their #8 wins the ball in our penalty area."
                else: msg = f"Our #{first['shirt']} receives. Nearest opponent at receipt: {gap:.1f} m."
                write_text(im,msg,column,464,.59)
                detail=""
                if ground and tick>=518:
                    detail="The prompt suggested #5." if tick<=kick["tick"] else "The engine selected #4 at contact."
                elif not ground and tick>=519:
                    detail=("Inkling turned upfield just after requesting the lob." if tick<=kick["tick"]
                            else "Prompt estimate: 10-18 m." if tick<first["tick"]
                            else f"Prompt estimate: 10-18 m. Actual kick to receipt: {travelled:.0f} m.")
                if detail:write_text(im,detail,column,489,.49)
            n = 18 if tick in (532,538,559,573) else 3
            pipe.write(im.tobytes()*n);count += n
    assert enc.returncode == 0
    stream = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                       "-show_entries","stream=codec_name,nb_read_frames","-of","json",str(tmp)]))["streams"][0]
    assert stream["codec_name"] == "h264" and int(stream["nb_read_frames"]) == count
    tmp.replace(dst)
    print(dst, count)


if __name__=="__main__": main()
