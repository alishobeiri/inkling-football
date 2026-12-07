"""Run the fixed reference once on the exact official medium seeds for this pass prompt."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT,play
from compare_pass_roles_in_matches import BASE
from compare_pending_pass_matches import verify_one
from compare_two_release_routes import OUT
from match_store import save
from qualify_inkling import LADDER

if __name__=="__main__":
    args=sys.argv[1:]
    mode=args[0] if args else "matches"
    root,variant=(Path(args[1]),args[2]) if len(args)==3 else (OUT,"routes")
    matches=[p.parent for p in (LADDER/"medium").glob("*/frozen.json") if json.loads(p.read_text())["source"]==str((root/"confirmation"/variant).resolve())]
    assert len(matches)==1
    frozen=matches[0];design=json.loads((frozen/"frozen.json").read_text())
    assert len(design["seeds"])==len(set(design["seeds"]))==20 and design["difficulty"]=="medium"
    dest=root/"official-reference";dest.mkdir(exist_ok=True)
    frozen_json(dest/"comparison.json",dict(source=str(BASE),qualification=str(frozen),seeds=design["seeds"],purpose="Matched reference only; independent of the official qualification rule."))
    if mode in ("verify","verify-candidate"):
        source=frozen if mode=="verify-candidate" else dest
        with ProcessPoolExecutor(max_workers=2) as pool:
            checks=list(pool.map(verify_one,[source/f"match-{s}.json" for s in design["seeds"]]))
        save(dest/("candidate-verified.json" if mode=="verify-candidate" else "verified.json"),checks)
    else:
        if not (dest/"summary.json").is_file():
            play(dest,"medium","usual",design["seeds"],"frozen_comparison",None,None,None,BASE)
        subprocess.run([str(ROOT/".football/bin/python"),__file__,"verify",str(root),variant],check=True)
        r=json.loads((dest/"summary.json").read_text());print([r[k] for k in ("wins","clean_wins","goals_for","goals_against")],flush=True)
