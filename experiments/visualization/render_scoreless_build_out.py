"""Show a physical short pass to a named teammate from a shared decision state."""
import json

from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from render_receiver_place_decision import render_pair
from test_scoreless_build_out import OUT

seed=19074
paths={m:OUT/"first"/m/f"match-{seed}.json" for m in ("usual","build")}
games={m:load_match(p) for m,p in paths.items()}
b=games["build"]["decisions"]
tick=next(i for i,r in enumerate(b) if r.get("outlet_intent") and r["reply"]!=r["outlet_intent"]["original"])
a=games["usual"]["decisions"]
assert a[tick]["state"]==b[tick]["state"] and (a[tick]["reply"],b[tick]["reply"])==("h","7")
assert b[tick]["outlet_intent"]["receiver"]==1
post=42
arms={}
for arm,g in games.items():
    rows=g["decisions"][tick:tick+post+1]
    arms[arm]=dict(buttons="".join(r["reply"] for r in rows),checks={str(j):state_hash(r["state"]) for j,r in enumerate(rows)})
    native=json.loads((paths[arm].parent/"native-touches"/paths[arm].name).read_text())["touches"]
    kick=next(e for e in native if tick<=e["tick"]<=tick+7 and e["team"]==0 and e["type"]=="kicked" and e["action"] in ("short pass","high pass"))
    first=next(r["state"]["possession"] for r in rows[1:] if r["state"]["possession"][0]>=0 and r["state"]["possession"]!=[0,6])
    if arm=="build":
        assert kick["action"]=="short pass" and kick["targets"][-1]==1 and first==[0,1]
    else:
        assert kick["action"]=="high pass" and first[0]==1
case=dict(seed=seed,tick=tick,arms=arms)
render_pair(paths["usual"],case,("usual","build"),("Original: early lob","Build-up: turn towards teammate #1"),
            OUT/"ground-outlet.mp4",headline="One own-half reception, two different passes",mark_decision=True,post_ticks=post)
save(OUT/"ground-outlet-example.json",dict(seed=seed,tick=tick,score={m:g["score"] for m,g in games.items()},
    selection="First changed fixture by seed. The original loft was taken by their #2. After the changed turn, "
    "the short pass reached our #1. Both full matches finished 1-0."))
