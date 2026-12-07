"""Reuse a verified incumbent fixture only when a coaching prompt cannot fire at any input."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import sleep

from choose_a_driven_free_kick import model,proposal
from choose_the_ground_restart import opening as restart
from compare_clean_defenses import frozen_json
from hard_evals import check,read,signature
from play_defensive_context_through_full_time import settings,study
from replay_box_entry_choices import fixtures
from switch_when_the_ball_bypasses_the_forward import opening as stranded
from trace_the_sprint_players_matches import load,trace_path


LOGS={"switch-for-loose-ball":["bypassed_choices"],
      "responding-free-kicks":["numbered_kick_choices"],"driven-free-kicks":["driven_restart_choices"],
      "choose-restart-receiver":["numbered_kick_choices","restart_aim_choices","restart_choices"]}


def scan(job):
    group,p=job
    d=load(trace_path(group,p))
    seed=d["seed"]
    base="reassess-duel-speed"+("-archive" if group=="archived" else "")
    source=study(base)/base/f"seed-{seed}.json"
    check(d["hashes"]==[signature(p),signature(source)],"Source games changed")
    parent=read(source)["records"][0]
    states=d["states"]
    check(len(d["tape"])==parent["decisions"]==3001 and len(states)==3002 and states[-1]["score"]==parent["challenger"],
          "Incomplete verified baseline")
    available={k:[] for k in LOGS}
    memory={}
    rows=[dict(state=s) for s in states]
    for t,key in enumerate(d["tape"]):
        s=states[t]
        cue=stranded(memory,t,s,key)
        if cue and cue["menu"] and s["possession"][0]==-1:
            available["switch-for-loose-ball"].append(t)
        if restart(rows,t,key):
            available["responding-free-kicks"].append(t)
            available["choose-restart-receiver"].append(t)
            if proposal(rows,t,key,model()):
                available["driven-free-kicks"].append(t)
    return dict(seed=seed,source=str(source),trace=signature(trace_path(group,p)),offers=available)


def install_absent(dest,record):
    # The full-match worker can finish a real simulation concurrently. Never replace its packet.
    with NamedTemporaryFile(dir=dest.parent,mode="w",delete=False) as tmp:
        staging=Path(tmp.name)
        try:
            json.dump(dict(records=[record]),tmp,separators=(",",":"))
            tmp.close()
            try:
                os.link(staging,dest)
                return True
            except FileExistsError:
                return False
        finally:
            staging.unlink(missing_ok=True)


def same(native,baseline,logs):
    return all(not native.get(k) for k in logs) and all(native.get(k)==baseline.get(k) for k in (
        "source_sha256","decisions","current","challenger","changes","first_changed_frame","buttons","end"))


def apply(group,name,rows):
    key=name+("-archive" if group=="archived" else "")
    d=study(key)
    check(read(d/"design.json")["coaching"]==settings(key),"Live coach differs from the scanned rule")
    folder=d/key
    zeros=[v for v in rows if not v["offers"][name]]
    if not zeros:
        return True
    anchor=zeros[0]
    original=read(Path(anchor["source"]))["records"][0]
    control=folder/f'seed-{anchor["seed"]}.json'
    if not control.exists():
        return False
    native=read(control)["records"][0]
    check("unchanged_speed_trajectory" not in native and same(native,original,LOGS[name]),
          "Native no-offer control differs from the sprint player")
    plan=d/"no-offer-reuse.json"
    if plan.is_file():
        return True
    installed=[]
    for v in zeros[1:]:
        ref=read(Path(v["source"]))["records"][0]
        dest=folder/f'seed-{v["seed"]}.json'
        if not dest.is_file():
            record=dict(ref,unchanged_speed_trajectory=v["trace"],**{k:[] for k in LOGS[name]})
            if install_absent(dest,record):
                installed.append(v["seed"])
        check(same(read(dest)["records"][0],ref,LOGS[name]),"Previously completed no-offer game diverged")
    frozen_json(plan,dict(code=signature(Path(__file__)),policy=settings(key),matches=len(rows),
        native_control=anchor["seed"],installed=installed,zero_offer=[v["seed"] for v in zeros],
        method="Scan every decision of the fully verified speed trajectory with this coach's trigger and "
        "cooldown. A zero-offer fixture has no possible first different input. Verify the first zero-offer "
        "fixture in original fixture order through the independently run candidate, then reuse exact full "
        "baseline tapes for other zero-offer fixtures. Every fixture with an offer runs the live policy."))
    print(key,len(zeros),"zero-offer matches;",len(installed),"identical tapes reused",flush=True)
    return True


def main():
    group,*names=sys.argv[1:]
    check(group in ("public","archived") and names and set(names)<=LOGS.keys(),"Expected group and supported coaches")
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(scan,[(group,p) for p in fixtures()[group]]))
    pending=names.copy()
    while pending:
        for name in pending.copy():
            if apply(group,name,rows):
                pending.remove(name)
        if pending:
            sleep(10)


if __name__=="__main__":
    main()
