"""Use Astra and Fable to revise the goalkeeper's response to a blocked central lane."""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match,save

if __name__=="__main__":
    load_dotenv(ROOT/".env")
    root=ROOT/"runs/tinker-imitation/scout-corrected"
    folder=root/"coached-keeper"
    folder.mkdir(exist_ok=True)
    games=[load_match(root/"all"/f"match-{s}.json") for s in (1714,1716)]
    cases=[row for path in sorted((root/"keeper-probes").glob("seed-*.json"))
           for row in json.loads(path.read_text()) if row["lead"]==0 and row["sequence"] in ("recorded","hold","short","loft")]
    brief=("Write only a compact keeper instruction of up to 40 words that can be appended to a live observation. "
           "It only appears when the keeper holds the ball under a central block. The observation supplies whether "
           "the nearest opponent is straight ahead or offset, and if the ball is at the goal line or farther out. "
           "Available buttons in this situation are p=short distribution, h=loft and 5=hold. "
           "We replayed 60 ticks from identical positions with a short opening change to the native controls and then the "
           "original actions. In seed 1714 the keeper picked up the ball at the goal line with the opponent offset, "
           "whereas in 1716 the keeper picked it up farther out with the opponent directly ahead. A targeted replay "
           "can suggest a hypothesis but cannot establish an improvement in whole matches. "
           "Returned instruction must omit seed numbers and apply only to the visible situation. "
           "Replay data: "+json.dumps(cases,separators=(",",":")))
    save(folder/"coach-evidence.json",dict(brief=brief))
    output=folder/"fable.txt"
    if not output.exists():
        output.write_text(coach(games,folder,brief).strip()+"\n")
    advice=output.read_text().split("\n\n",1)[0].strip()
    if not advice or len(advice.split())>65:
        raise ValueError("The coaches did not return a short pitch instruction")
    shutil.copyfile(root/"all/tactics.txt",folder/"tactics.txt")
    cfg=json.loads((root/"all/features.json").read_text())
    save(folder/"features.json",dict(cfg,keeper_release=advice))
    print(advice)
