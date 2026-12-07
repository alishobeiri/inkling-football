"""Play the recorded defense and the new first-step prompt from the same turnover states."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_turnover_steps import bearing_velocity,events,metres,OUT
from evaluate_inkling import DecisionCache,SCENARIO,simulator_slot
from match_store import load_match,save
from phase_controls import native_controls,options,keys_for
from player_context import messages_at
from sampling_protocol import policy_id
from test_turnover_steps import SYSTEM,SOURCE,CACHE
from turnover_steps import briefing

DEST=OUT/"paired-turnovers"


def engine(path):
    from football_loop import football,state
    g=load_match(path);rows=g["decisions"];seed=g["seed"]
    fs=dict(g["features"],turnover_steps=dict(system=SYSTEM))
    candidate=dict(g,features=fs)
    turns={c["tick"]:c for c in events(g) if c["gap"]>=1 and briefing(g,c["tick"]) and c["tick"]+12<len(rows)}
    names,indices,_=native_controls(*options(fs));buttons=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    checkpoint=(SOURCE/"sampler-checkpoint.txt").read_text().strip()
    @lru_cache(maxsize=2048)
    def lookup(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def frame(s,k,n):
        return dict(ball=metres(s["ball"]),shirt=metres(s["ours"][n]),on=s["active"],button=k,ours=[metres(p) for p in s["ours"]],theirs=[metres(p) for p in s["theirs"]],owner=s["possession"])
    cases=[]
    with simulator_slot():
        env=football.create_environment(env_name=SCENARIO,representation="raw",other_config_options=dict(
            game_engine_random_seed=seed,episode_number=seed%2,action_set=names,render_resolution_x=960,render_resolution_y=540))
        try:
            obs=env.reset()[0]
            for t,r in enumerate(rows):
                if t in turns:
                    n=r["state"]["active"];start=state(obs,12,fs);assert start==r["state"]
                    shot=env.get_state()
                    baseline=[frame(e["state"],e["reply"],n) for e in rows[t:t+13]]
                    hist=rows[max(0,t-42):t];got=[]
                    for j in range(13):
                        s=state(obs,12,fs);candidate["decisions"]=hist+[dict(state=s,frame=t+j)]
                        a,b=messages_at(candidate,len(hist))
                        k=lookup(a["content"],b["content"])
                        got.append(frame(s,k,n))
                        if j<12:
                            obs=env.step(indices[buttons[k]])[0][0]
                            hist=hist+[dict(state=s,reply=k,frame=t+j)]
                    def measure(track):
                        o=track[0]["shirt"];b=track[0]["ball"]
                        p=track[3]["shirt"]
                        return dict(radial=round(bearing_velocity(o,b,[p[0]-o[0],p[1]-o[1]]),3),
                                    same_shirt=all(x["on"]==n for x in track[:4]),
                                    regained=any(x["owner"][0]==0 for x in track[1:11]))
                    cases.append(dict(tick=t,shirt=n,prior=[frame(e["state"],e["reply"],n) for e in rows[t-5:t]],
                                      prompt=briefing(g,t)[0],usual=measure(baseline),turn=measure(got),
                                      original=baseline,changed=got))
                    env.set_state(shot)
                obs=env.step(indices[r["action"]])[0][0]
            assert list(map(int,obs["score"]))==g["score"]
        finally:
            env.close();db.close()
    save(DEST/f"seed-{seed}.json",dict(seed=seed,cases=cases))


def collect(path,cache):
    dest=DEST/("seed-"+path.name.split("-")[-1])
    if dest.is_file():return
    with subprocess.Popen([str(ROOT/".football/bin/python"),"-u",__file__,"--engine",str(path)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd=ROOT) as proc:
        for line in proc.stdout:
            system,txt=json.loads(line);proc.stdin.write(json.dumps(cache.choose(txt,system))+"\n");proc.stdin.flush()
        if proc.wait():raise RuntimeError(path)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    DEST.mkdir(exist_ok=True,parents=True)
    ps=sorted(SOURCE.glob("match-*.json"))
    assert len(ps)==20
    cache=DecisionCache(CACHE,"",(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda p:collect(p,cache),ps))
    finally:cache.db.close()
    cases=[c for p in sorted(DEST.glob("seed-*.json")) for c in json.loads(p.read_text())["cases"]]
    same=[c for c in cases if all(c[m]["same_shirt"] for m in ("usual","turn"))]
    summary=dict(games=len(ps),all_triggered_turnovers=len(cases),both_keep_shirt=len(same),
                 first_button_changed=sum(c["original"][0]["button"]!=c["changed"][0]["button"] for c in cases))
    for method in ("usual","turn"):
        summary[method]=dict(away=sum(c[method]["radial"]<-.25 for c in same),
            mean_radial_m=round(sum(c[method]["radial"] for c in same)/len(same),3) if same else None,
            regained_1s=sum(c[method]["regained"] for c in cases))
    save(DEST/"result.json",summary);print(summary,flush=True)


if __name__=="__main__":
    if "--engine" in sys.argv:engine(Path(sys.argv[-1]))
    else:main()
