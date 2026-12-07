"""Show the first field example in each direction where turning changed who won possession."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from audit_pre_receipt_motion import groups
from finish_ground_outlet_matches import state_hash
from match_store import load_match, save
from play_crowded_warning import read
from probe_first_ground_pass_aim import OUT
from render_receiver_place_decision import render_pair


def main():
    examples = {}
    for path in sorted(groups()["screen"]):
        cases = read(OUT / "screen" / path.name.replace("match-", "seed-"))["records"]
        physical = read(OUT / "physical" / "screen" / path.name)
        for row, contact in zip(cases, physical, strict=True):
            if row["chosen"] == "p":
                continue
            loss = [row["arms"][arm]["own_half_loss"] for arm in ("current","read")]
            first = [contact["arms"][arm]["first"] for arm in ("current","read")]
            if not all(first) or loss[0] == loss[1] or loss != [bool(e["side"]) for e in first]:
                continue
            examples.setdefault("kept" if loss[0] else "lost", (path,row,contact))
    assert set(examples) == {"kept","lost"}
    with TemporaryDirectory() as tmp:
        report = {}
        for label in ("kept","lost"):
            path,r,c = examples[label]
            rows = load_match(path)["decisions"]
            tick = r["tick"]
            meta = dict(seed=r["seed"], tick=tick, arms={})
            for arm,v in r["arms"].items():
                checks = {str(j):state_hash(rows[tick+j]["state"]) for j in (range(61) if arm=="current" else [0])}
                meta["arms"][arm] = dict(buttons=v["buttons"],checks=checks)
            title = "Turning kept possession" if label=="kept" else "The immediate pass kept possession"
            render_pair(path,meta,("current","read"),("Pass immediately","Turn toward another teammate"),Path(tmp)/(label+".mp4"),
                        headline=title,mark_decision=True,post_ticks=60)
            report[label] = dict(seed=r["seed"],tick=tick,expected_target=r["tag"]["receiver"],contacts=c)
        dest = OUT / "turn-before-passing.mp4"
        partial = dest.with_suffix(".partial.mp4")
        subprocess.run(["ffmpeg","-y","-nostdin","-v","error","-i",tmp+"/kept.mp4","-i",tmp+"/lost.mp4",
                        "-filter_complex","[0:v][1:v]concat=n=2:v=1:a=0[v]","-map","[v]","-c:v","libx264",
                        "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(partial)],check=True)
        stream = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                        "-show_entries","stream=codec_name,width,height,nb_read_frames,duration","-of","json",str(partial)]))["streams"][0]
        assert stream["codec_name"] == "h264" and int(stream["nb_read_frames"]) == 312
        partial.replace(dest)
        save(OUT/"replay-examples.json",dict(examples=report,stream=stream))


if __name__ == "__main__":
    main()
