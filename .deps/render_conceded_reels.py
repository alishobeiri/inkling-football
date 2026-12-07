"""Render and verify every goal in a reviewed cohort, then join the clips with MP4 chapters."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory
import sys

import cv2
import numpy as np

from audit_backward_flights import OUT
from football_loop import football,state
from match_store import load_match,save
from phase_controls import options,native_controls

DEST=OUT/"conceded-replays"
ARCHIVE=OUT.parent/"return-first-touch/confirmation"
GROUPS={"20_win_hard":("20-win hard run",OUT/"development/hard/ground_aim"),
        "archived_hard":("Earlier hard matches",ARCHIVE/"hard/usual"),
        "archived_medium":("Earlier medium matches",ARCHIVE/"medium/usual")}
ORIGINS={"own_half_turnover":"Ball lost in our half","opposing_half_turnover":"Ball lost in their half",
         "free_kick":"Free-kick buildup","kickoff":"Kickoff buildup","corner":"Corner buildup",
         "throw_in":"Throw-in buildup","goal_kick":"Goal-kick buildup","penalty":"Penalty"}


def probe(path):
    result=subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames,codec_name,width,height,avg_frame_rate:format=duration",
        "-of","json",str(path)])
    d=json.loads(result)
    s=d["streams"][0]
    assert (s["codec_name"],s["width"],s["height"],s["avg_frame_rate"])==("h264",960,624,"10/1")
    return int(s["nb_read_frames"])


def clock(tick):
    minutes,seconds=divmod(round(tick*1.8),60)
    return f"{minutes:02d}:{seconds:02d}"


def caption(case):
    if case.get("offside_restart"):return "Opponent's free kick after our offside"
    if case["backward_flight"]:return "Backward aerial ball into our goal"
    return ORIGINS.get(case["origin"]["kind"],case["origin"]["kind"].replace("_"," ").title()+" buildup")


def write_text(canvas,value,x,y,scale=.64):
    cv2.putText(canvas,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,(232,238,236),1,cv2.LINE_AA)


def render_game(job):
    group,seed,events,title_folder,directory=job
    title,folder=title_folder
    g=load_match(folder/f"match-{seed}.json")
    fs=g["features"]
    rows=g["decisions"]+[dict(state=g["final_state"])]
    assert len(events)==g["score"][1]
    entries=[]
    for number,event in events:
        tick=event["tick"]
        begin=max(0,tick-110)
        # Include the turnover or restart whenever it is just outside the usual lead-up.
        if tick-165<=event["origin"]["tick"]<begin:begin=max(0,event["origin"]["tick"]-4)
        previous_goal=max((i for i in range(begin,tick) if rows[i]["state"]["score"]!=rows[tick-1]["state"]["score"]),default=-1)
        begin=max(previous_goal+1,begin)
        name=f"goal-{number:02d}-seed-{seed}-tick-{tick}.mp4"
        frames=tick-begin+1+12
        entries.append(dict(layout=3,number=number,seed=seed,tick=tick,begin=begin,name=name,frames=frames,
                            game_clock=clock(tick),score=event["score"],buildup=caption(event)))
    index=directory/group/"index.json"
    current=index.exists() and all(r.get("layout")==3 for r in json.loads(index.read_text()))
    if current and all((directory/group/e["name"]).is_file() and probe(directory/group/e["name"])==e["frames"] for e in entries):
        return entries
    name,ids,_=native_controls(*options(fs))
    cfg=dict(env_name=json.loads((folder/"settings.json").read_text())["scenario"],representation="raw",
             other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set=name,
                                       render_resolution_x=960,render_resolution_y=540))
    core=football.create_environment(**cfg)
    cam=None
    try:
        raw=core.reset()[0]
        t=0
        for e in entries:
            # Closely spaced goals start after the preceding goal and never overlap.
            while t<e["begin"]:
                raw=core.step(ids[rows[t]["action"]])[0][0]
                t+=1
            assert t==e["begin"]
            if cam is None:
                cam=football.create_environment(**cfg,render=True)
                cam.reset()
            cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
            dest=directory/group/e["name"]
            tmp=dest.with_suffix(".partial.mp4")
            cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x624","-r","10",
                 "-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","19","-preset","veryfast",
                 "-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc,enc.stdin as sink:
                while t<=e["tick"]:
                    expected=rows[t]["state"]
                    assert state(raw,12,fs)==expected
                    v=cam.unwrapped.observation()[0]
                    if state(v,12,fs)!=expected:
                        cam.set_state(core.get_state());cam.disable_render();cam.render("rgb_array")
                        v=cam.unwrapped.observation()[0]
                    assert state(v,12,fs)==expected
                    im=np.full((624,960,3),(24,32,29),np.uint8)
                    im[:540]=v["frame"]
                    gf,ga=expected["score"]
                    # Restoring a spectator snapshot does not refresh the native scoreboard widget.
                    cv2.rectangle(im,(151,2),(469,38),(28,39,32),cv2.FILLED)
                    write_text(im,f"{clock(t)}    INK {gf} - {ga} CPU",161,27,.66)
                    write_text(im,f"{title}   |   Goal {e['number']:02d}   |   Match {seed}",18,570,.63)
                    score=f"Inkling {gf} - {ga} CPU"
                    width=cv2.getTextSize(score,cv2.FONT_HERSHEY_SIMPLEX,.68,1)[0][0]
                    write_text(im,score,942-width,570,.68)
                    write_text(im,e["buildup"],18,605)
                    write_text(im,"Goal conceded" if t==e["tick"] else f"Controlled #{expected['active']}",690,605,.60)
                    sink.write(im.tobytes())
                    if t==e["tick"]:
                        assert expected["score"]==e["score"] and ga==rows[t-1]["state"]["score"][1]+1
                        sink.write(im.tobytes()*12)
                        break
                    button=ids[rows[t]["action"]]
                    raw=core.step(button)[0][0];cam.step(button)
                    t+=1
            if enc.returncode or probe(tmp)!=e["frames"]:raise RuntimeError(dest)
            tmp.replace(dest)
    finally:
        if cam:cam.close()
        core.close()
    return entries


def main(group,report=None,title_folder=None,directory=DEST):
    if report is None:report=json.loads((OUT/"conceded-goals.json").read_text())[group]
    if title_folder is None:title_folder=GROUPS[group]
    folder=directory/group
    folder.mkdir(exist_ok=True,parents=True)
    jobs={}
    for number,r in enumerate(report["cases"],1):
        jobs.setdefault(r["seed"],[]).append((number,r))
    with ProcessPoolExecutor(max_workers=2) as pool:
        entries=[e for batch in pool.map(render_game,[(group,seed,cases,title_folder,directory) for seed,cases in jobs.items()]) for e in batch]
    entries.sort(key=lambda e:e["number"])
    assert len(entries)==report["summary"]["conceded"]
    dest=directory/(group+".mp4")
    chapter=[";FFMETADATA1"]
    position=0
    for e in entries:
        e["start_seconds"]=position/10
        chapter.extend(["[CHAPTER]","TIMEBASE=1/1000",f"START={position*100}",f"END={(position+e['frames'])*100}",
                        f"title=Goal {e['number']} - {e['game_clock']} - {e['buildup']}"])
        position+=e["frames"]
    with TemporaryDirectory(dir=folder) as tmp:
        temp=Path(tmp)
        manifest=temp/"parts.txt"
        manifest.write_text("".join(f"file '{folder/e['name']}'\n" for e in entries))
        metadata=temp/"chapters.txt"
        metadata.write_text("\n".join(chapter)+"\n")
        video=temp/"review.mp4"
        subprocess.run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",str(manifest),"-i",str(metadata),
                        "-map","0:v:0","-map_metadata","1","-map_chapters","1","-c","copy","-movflags","+faststart",str(video)],check=True)
        assert probe(video)==position
        chapters=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_chapters","-of","json",str(video)]))["chapters"]
        assert len(chapters)==len(entries)
        video.replace(dest)
    save(folder/"index.json",entries)
    title=title_folder[0]
    lines=[f"# {title}","",f"{len(entries)} conceded goals from {report['summary']['matches']} full matches. Select a goal number to open its clip.","",
           "| Goal | Reel time | Approx. match time | Match | Score after goal | Buildup |","|---:|---:|---:|---:|---|---|"]
    for e in entries:
        m,s=divmod(int(e["start_seconds"]),60)
        lines.append(f"| [{e['number']}]({folder/e['name']}) | {m}:{s:02} | {e['game_clock']} | {e['seed']} | {e['score'][0]}–{e['score'][1]} | {e['buildup']} |")
    (directory/(group+"-clips.md")).write_text("\n".join(lines)+"\n")
    print(group,len(entries),"goals",position/10,"seconds",flush=True)


def combine():
    assembled=[]
    for group in GROUPS:
        entries=json.loads((DEST/group/"index.json").read_text())
        assert all(e["layout"] in (2,3) for e in entries)
        assembled.extend((group,e) for e in entries)
    chapter=[";FFMETADATA1"]
    index=["# Conceded goals","","Select a goal number to open the individual 3-D clip.","",
           "| Group | Goal | Reel time | Match | Buildup |","|---|---:|---:|---:|---|"]
    position=0
    for group,e in assembled:
        title=GROUPS[group][0]
        seconds=position//10
        chapter.extend(["[CHAPTER]","TIMEBASE=1/1000",f"START={position*100}",f"END={(position+e['frames'])*100}",
                        f"title={title} - Goal {e['number']} - {e['buildup']}"])
        index.append(f"| {title} | [{e['number']}]({DEST/group/e['name']}) | {seconds//60}:{seconds%60:02} | {e['seed']} | {e['buildup']} |")
        position+=e["frames"]
    with TemporaryDirectory(dir=DEST) as tmp:
        temp=Path(tmp)
        manifest=temp/"inputs.txt"
        manifest.write_text("".join(f"file '{DEST/group/e['name']}'\n" for group,e in assembled))
        metadata=temp/"chapters.txt"
        metadata.write_text("\n".join(chapter)+"\n")
        video=temp/"all.mp4"
        subprocess.run(["ffmpeg","-v","error","-y","-f","concat","-safe","0","-i",str(manifest),"-i",str(metadata),
                        "-map","0:v:0","-map_metadata","1","-map_chapters","1","-c","copy","-movflags","+faststart",str(video)],check=True)
        assert probe(video)==position
        chapters=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_chapters","-of","json",str(video)]))["chapters"]
        assert len(chapters)==len(assembled)
        video.replace(DEST/"all-41-goals.mp4")
    (DEST/"all-clips.md").write_text("\n".join(index)+"\n")
    print(len(assembled),position/10,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="all":combine()
    else:main(sys.argv[1])
