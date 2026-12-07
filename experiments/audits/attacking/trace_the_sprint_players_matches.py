"""Reconstruct the sprint player's full Hard trajectories with physical kicks and selected receivers."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from audit_short_pass_aim import observer
from compare_challenge_followthrough import controls
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from grade_keeper_outlets_before_contact import physical_log
from hard_evals import check,read,signature,verified_game
from play_defensive_context_through_full_time import study
from replay_box_entry_choices import fixtures


POLICY="reassess-duel-speed"
OUT=study(POLICY)/"native-trajectories"


def trace_path(group,path):
    return OUT/group/(path.stem+".json.gz")


def load(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def replay(job):
    group,path=job
    policy=POLICY if group=="public" else POLICY+"-archive"
    seed=int(path.stem[6:])
    packet=study(policy)/policy/f"seed-{seed}.json"
    stamp=[signature(path),signature(packet)]
    dest=trace_path(group,path)
    if dest.is_file():
        check(load(dest)["hashes"]==stamp,"Different sprint match source")
        return
    game=verified_game(path.parent,seed)
    r=read(packet)["records"][0]
    rows=game["decisions"]
    tape=controls(r,"".join(e["reply"] for e in rows))
    check(stamp[0]==r["source_sha256"],"Different kickoff")
    api=observer()
    from football_loop import state
    with simulator_slot(),TemporaryDirectory() as tmp:
        env,keys,ids=setup(game,path)
        log=Path(tmp)/"contacts"
        try:
            raw=env.reset()[0]
            check(api.football_audit_open(bytes(log))==0,"Native contact observer did not open")
            states=[]
            for t,key in enumerate(tape):
                s=state(raw,game["view"],game["features"])
                if r["first_changed_frame"] is None or t<=r["first_changed_frame"]:
                    check(s==rows[t]["state"],"Native prefix differs")
                states.append(s)
                api.football_audit_step(t)
                raw=env.step(ids[keys[key]])[0][0]
            end=state(raw,game["view"],game["features"])
            states.append(end)
            expected=r["end"] if r["first_changed_frame"] is not None else state_hash(game["final_state"])
            check(len(tape)==3001 and end["score"]==r["challenger"] and state_hash(end)==expected,"Different final match")
        finally:
            api.football_audit_open(None)
            env.close()
        touches=physical_log(log.read_text().splitlines())
    data=dict(seed=seed,hashes=stamp,tape=tape,score=end["score"],states=states,touches=touches,changes=r["changes"])
    with NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        staged=Path(f.name)
        try:
            with gzip.GzipFile(fileobj=f,mode="wb",compresslevel=1,mtime=0) as stream:
                stream.write(json.dumps(data,separators=(",",":")).encode())
            f.close()
            staged.replace(dest)
        finally:
            staged.unlink(missing_ok=True)


def main():
    OUT.mkdir(exist_ok=True)
    groups=fixtures()
    frozen_json(OUT/"design.json",dict(implementation=signature(Path(__file__)),fixtures={
        g:[str(p) for p in groups[g]] for g in ("public","archived")},method="Record every state and native foot "
        "contact while reconstructing each complete frozen sprint match. Verify the shared trajectory through the "
        "first different input, the full-time score and the complete final state. Keep fresh confirmation sealed."))
    with ProcessPoolExecutor(3) as pool:
        for group in ("public","archived"):
            (OUT/group).mkdir(exist_ok=True)
            list(pool.map(replay,[(group,path) for path in groups[group]]))
            print(group,len(groups[group]),"verified full trajectories",flush=True)


if __name__=="__main__":
    main()
