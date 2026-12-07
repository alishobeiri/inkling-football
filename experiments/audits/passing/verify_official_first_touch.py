"""Rebuild the selected goal sequences from kickoff and verify all intervention branches."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match, save
from replay_official_first_touch import OUT,PARENT


def check(file):
    from football_loop import state
    cases=json.loads(file.read_text())["records"]
    folder=Path(json.loads((PARENT/"qualification.json").read_text())["path"])
    g=load_match(folder/file.name.replace("seed-","match-"))
    verified=0
    with simulator_slot():
        for c in cases:
            for a in c["arms"].values():
                env,keys,ids=setup(g,folder/file.name.replace("seed-","match-"))
                try:
                    raw=env.reset()[0]
                    for r in g["decisions"][:c["start"]]:
                        raw=env.step(ids[r["action"]])[0][0]
                    initial=state(raw,12,g["features"])
                    assert initial==g["decisions"][c["start"]]["state"]
                    for t,k in enumerate(a["buttons"],1):
                        raw=env.step(ids[keys[k]])[0][0]
                        if str(t) in a["checks"]:
                            s=state(raw,12,g["features"])
                            assert state_hash(s)==a["checks"][str(t)]
                    assert [s["score"][j]-initial["score"][j] for j in (0,1)]==a["goals"]
                    verified+=1
                finally:env.close()
    return dict(file=file.name,branches=verified)


if __name__=="__main__":
    files=sorted((OUT/"replays").glob("seed-*.json"))
    assert len(files)==3
    with ProcessPoolExecutor(max_workers=3) as pool:out=list(pool.map(check,files))
    save(OUT/"verified.json",out)
    print(sum(q["branches"] for q in out),"verified")
