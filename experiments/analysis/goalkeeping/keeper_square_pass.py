"""Evaluate a prespecified keeper rule which leaves the keeper home when an open square pass exists."""
import json
import sys
from collections import Counter

from probe_keeper_angle import OUT
from probe_pass_handoff import ROOT,SOURCES
from keeper_support import open_square_pass
from match_store import load_match,save
from qualify_inkling import file_hash


def main(stage):
    design=dict(source=file_hash(ROOT/"keeper_support.py"),parent="rush12",
                rule="Only call out the keeper when the attacker lacks an open onside square pass. Treat an onside teammate within 4–16 metres, no more than four metres behind, within 17 metres of the centre, with 3.25 m of free space and 1.4 m of passing-lane clearance as open.",
                gate="On both splits require fewer conceded than the ordinary and matched sham continuations, fewer conceded than always calling in the qualifying positions, at least ten measured keeper movements over half a metre and no loss of goals scored against ordinary play.")
    path=OUT/"square-pass-design.json"
    if path.exists():assert json.loads(path.read_text())==design
    else:save(path,design)
    if stage=="design":return
    aggregate=OUT/(stage+".json")
    if not aggregate.exists():raise ValueError("Native split must have completed")
    files=sorted((OUT/stage).glob("seed-*.json"))
    assert len(files)==40
    stats={m:Counter() for m in ("usual","always","selective","sham")}
    groups={s:Counter() for s in ("alone","square_open")}
    for f in files:
        name=f.name.replace("seed-","match-")
        options=[OUT.parent/p/"development/hard/usual"/name for p in SOURCES]
        src,=[p for p in options if p.exists()]
        rows=load_match(src)["decisions"]
        for c in json.loads(f.read_text()):
            o=c["outcomes"]
            square=open_square_pass(rows[c["tick"]]["state"])
            groups["square_open" if square else "alone"].update(cases=1,usual=o["usual"]["ga"],rush=o["rush12"]["ga"])
            for key,pick in (("usual","usual"),("always","rush12"),("selective","usual" if square else "rush12"),
                             ("sham","usual" if square else "sham12")):
                stats[key].update(windows=1,ga=o[pick]["ga"],gf=o[pick]["gf"],moved=o[pick].get("keeper_moved_m",0)>.5)
    s=stats["selective"]
    passed=(s["ga"]<min(stats[k]["ga"] for k in ("usual","sham","always"))
            and s["moved"]>=10 and s["gf"]>=stats["usual"]["gf"])
    result=dict(split=stage,stats=stats,groups=groups,passed=passed)
    save(OUT/(stage+"-square-pass.json"),result)
    print(result,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
