"""Give the two coaches observed passing threats and measured false alarms."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match,save

RUN=ROOT/"runs/tinker-imitation/concession-risk"
OUT=RUN/"inside-runner/coaching"


if __name__=="__main__":
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True,parents=True)
    source=RUN/"midfield-screen/development/usual"
    games=[load_match(source/f"match-{s}.json") for s in (7351,7352,7359,7363)]
    reviewed=ROOT/"runs/staged-reliability/medium/20261202T034851435247Z/goal-review"
    evidence=json.loads((reviewed/"replication.json").read_text())
    recognition=json.loads((OUT.parent/"recognition.json").read_text())
    request=("Write at most 65 words for the single controlled defender @ facing a winger. The model will see "
       "two legal buttons in neutral order, with action, whether the pass has left the foot, whether another defender "
       "contains the winger, distance to the runner, and whether @ is goal-side. "
       "Tell it when to trust that inside runner, when to keep its current defensive job, and what changes after release. "
       "Avoid a blanket order to chase, switch, or sit back. The full twenty-game review found six of nine goals followed "
       "an inward pass; only three of sixteen did in forty different medium matches. In those forty, just three of "
       "34 actionable early warnings foretold the right recipient within 2.8 seconds. On completed inward passes, "
       "0.2 seconds after release the receiver estimate was right in 64 of 68 situations with a reachable marking "
       "assignment. Metrics describe different denominators. Treat the early forecast as uncertain. Use only football "
       "instructions in the final briefing.")
    save(OUT/"evidence.json",dict(seeds=[g["seed"] for g in games],review=evidence,recognition=recognition,request=request))
    final=OUT/"fable.txt"
    if not final.exists():final.write_text(coach(games,OUT,request).strip()+"\n")
    print(final.read_text(),flush=True)
