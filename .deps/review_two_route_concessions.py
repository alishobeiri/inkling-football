"""Trace scoring sequences in the player that compares both receivers at contact."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import sys

from compare_two_release_routes import OUT
from match_store import save
from review_sprint_concessions import analyze


def main(stage):
    if stage=="qualification":
        from pathlib import Path
        folder=Path(json.loads((OUT/"qualification.json").read_text())["path"])
    else:
        folder=OUT/stage/"routes"
    ps=sorted(folder.glob("match-*.json"));assert len(ps)==20
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for goals in pool.map(analyze,ps) for r in goals]
    counts=Counter(r["origin"]["kind"] for r in rows)
    actions=Counter(r["last_ours"]["action"] for r in rows if r["origin"]["kind"]=="own_half_turnover" and r["last_ours"])
    for r in rows:r.pop("sprint_choices_last_10s")
    save(OUT/(stage+"-concessions.json"),dict(source=str(folder),goals=rows,origins=counts,last_native_action_on_own_half_turnovers=actions))
    print(stage,counts,actions,flush=True)


if __name__=="__main__":
    for stage in sys.argv[1:]:main(stage)
