"""Compare a turn away, a safe return pass, and a wide cross from the same native position."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys

from probe_pass_handoff import ROOT, SOURCES
from branch_return_run import collect
from evaluate_inkling import DecisionCache, simulator_slot
from match_store import load_match, save
from passing_targets import held_key
from phase_controls import keys_for, native_controls, options
from player_context import messages_at
from possession_routes import cross_choices, fresh_touch, recycled
from sampling_protocol import policy_id

OUT = ROOT / "runs/hard-development/possession-choices"
CACHE = ROOT / "runs/reliability/v03/hosted-actions.sqlite"
WINDOW = 60


def opportunity(rows, i):
    s = rows[i]["state"]
    n = s["active"]
    if (not n or s["mode"] != "normal" or s["possession"] != [0, n] or not fresh_touch(rows, i)):
        return {}
    previous = rows[i-1]["state"] if i else None
    choices = (cross_choices(s, previous) if s["ball"][0] > .46
               else recycled(s, previous))
    ans = {}
    for key, (tag, _, number) in (choices or {}).items():
        mode = {"turn":"retreat", "aim_back":"back", "back_pass":"back", "aim_cross":"cross", "cross":"cross"}[tag]
        heading = held_key(s) if key in ("p","h") else key
        ans[mode] = (heading, number)
    return ans


def run_engine(path, group, review_receipt=False):
    from football_loop import football, state
    g = load_match(path)
    rows, fs, seed = g["decisions"], g["features"], g["seed"]
    scenario = json.loads((path.parent/"settings.json").read_text())["scenario"]
    assert scenario == "11_vs_11_hard_stochastic"
    cp = (path.parent/"sampler-checkpoint.txt").read_text().strip()
    assert cp == (OUT/"sampler-checkpoint.txt").read_text().strip()
    db = sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro", uri=True)
    @lru_cache(maxsize=8192)
    def choose(system, text):
        r = db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?", (policy_id(cp,system),text)).fetchone()
        if r:
            return json.loads(r[0])["key"]
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    name, ids, _ = native_controls(*options(fs))
    keys = keys_for(*options(fs))
    starts, last, counts = {}, {}, Counter()
    for i in range(len(rows)-WINDOW):
        for mode,cue in opportunity(rows,i).items():
            if i-last.get(mode,-WINDOW) >= WINDOW and counts[mode] < 4:
                starts.setdefault(i,{})[mode] = cue
                counts[mode] += 1
                last[mode] = i
    records = []
    destination = OUT
    prior = {}
    if review_receipt:
        destination = OUT/"first-touch"
        cases = json.loads((OUT/group/path.name.replace("match-","seed-")).read_text())["records"]
        prior = {r["tick"]:r for r in cases if "back" in r["cues"] and
                 r["outcomes"]["back"]["recipient"]==r["cues"]["back"][1]}
        starts = {i:{"back":starts[i]["back"],"settle":starts[i]["back"],"move":starts[i]["back"]} for i in prior}
    with simulator_slot():
        env = football.create_environment(env_name=scenario, representation="raw", other_config_options=dict(
            game_engine_random_seed=seed, episode_number=seed%2, action_set=name,render_resolution_x=960,render_resolution_y=540))
        try:
            raw = env.reset()[0]
            for i,row in enumerate(rows):
                if i in starts:
                    snap = env.get_state()
                    origin = row["state"]
                    assert state(raw,12,fs) == origin
                    outcomes = {}
                    branches = starts[i] if review_receipt else {"usual":(None,None),**starts[i]}
                    for mode,(head,number) in branches.items():
                        env.set_state(snap)
                        s = origin
                        previous = rows[i-1]["state"] if i else None
                        history = rows[:i].copy()
                        kicked, lost, receipt, recipient, issued = None,None,None,None,[]
                        last_owned = 0
                        for age in range(WINDOW):
                            key = None
                            t = i+age
                            if mode == "usual":
                                key = rows[t]["reply"]
                            else:
                                history.append(dict(frame=t,state=s))
                                same = (s["score"] == origin["score"] and s["mode"] == "normal" and
                                        s["possession"] == origin["possession"] and s["active"] == origin["active"])
                                if review_receipt and age < prior[i]["outcomes"]["back"]["received"]:
                                    key = dict(prior[i]["outcomes"]["back"]["issued"]).get(age)
                                elif review_receipt:
                                    from return_first_touch import receive_button
                                    if age==prior[i]["outcomes"]["back"]["received"]:
                                        assert s["possession"]==[0,number] and receipt==age
                                        if mode!="back":key = receive_button(s,mode)
                                elif same and mode == "retreat" and age == 0:
                                    key = head
                                elif same and mode in ("cross","back") and age < 9:
                                    button = "h" if mode == "cross" else "p"
                                    if age == 0 and held_key(s) != head:
                                        key = head
                                    elif age <= 1 and held_key(s) == head and kicked is None:
                                        fresh = cross_choices(s,previous) if mode=="cross" else recycled(s,previous,require_block=False)
                                        if fresh and button in fresh and fresh[button][2] == number:
                                            key, kicked = button, age
                                    elif kicked is not None and age-kicked <= 7 and held_key(s) == head:
                                        key = "5"
                                if key is None:
                                    sysmsg,user = messages_at(dict(g,decisions=history),len(history)-1)
                                    key = choose(sysmsg["content"],user["content"])
                                else:
                                    issued.append([age,key])
                                history[-1].update(reply=key,action=keys[key])
                            batch,_,done,_ = env.step(ids[keys[key]])
                            assert not done
                            previous, s = s, state(batch[0],12,fs)
                            if mode == "usual":
                                assert s == rows[t+1]["state"]
                            side,shirt = s["possession"]
                            if s["mode"] != "normal" or s["score"] != origin["score"]:
                                break
                            if side >= 0:
                                last_owned = side
                            if lost is None and side==1:
                                lost=age+1
                            if lost is None and receipt is None and side==0 and shirt!=origin["active"]:
                                receipt,recipient=age+1,shirt
                        outcomes[mode] = dict(gf=s["score"][0]-origin["score"][0],ga=s["score"][1]-origin["score"][1],
                             lost=lost,received=receipt,recipient=recipient,last_owned=last_owned,issued=issued,kick=kicked,
                             stoppage=s["mode"]!="normal",end_x=s["ball"][0])
                    records.append(dict(seed=seed,tick=i,x=origin["ball"][0],cues=starts[i],outcomes=outcomes))
                    if review_receipt:
                        for k in ("lost","received","recipient","gf","ga","end_x","stoppage"):
                            assert outcomes["back"][k] == prior[i]["outcomes"]["back"][k]
                    env.set_state(snap)
                raw = env.step(ids[row["action"]])[0][0]
            assert state(raw,12,fs)==g["final_state"]
        finally:
            env.close()
            db.close()
    save(destination/group/path.name.replace("match-","seed-"),dict(seed=seed,records=records))


def report(cases):
    results={}
    for mode in ("retreat","back","cross"):
        groups={}
        for arm in ("usual",mode):
            c=Counter()
            for row in cases:
                if mode not in row["cues"]:
                    continue
                o = row["outcomes"][arm]
                c.update(cases=1,issued=bool(o["issued"]),kicked=o["kick"] is not None,
                         target_receipts=o["recipient"] is not None and o["recipient"]==row["cues"][mode][1],
                         teammate_receipts=o["recipient"] is not None,lost=o["lost"] is not None,
                         own_half_loss=o["lost"] is not None and row["x"]<0,
                         gf=o["gf"],ga=o["ga"])
            groups[arm]=c
        results[mode]=groups
    return results


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    splits={group:[p for src in sources for p in sorted((OUT.parent/src/"development/hard/usual").glob("match-*.json"))[:10]]
            for group,sources in (("development",SOURCES[:2]),("reserved",SOURCES[2:]))}
    paths=[p for ps in splits.values() for p in ps]
    assert len(paths)==len({p.name for p in paths})==40
    checkpoints={(p.parent/"sampler-checkpoint.txt").read_text() for p in paths}
    assert len(checkpoints)==1
    cp=checkpoints.pop()
    (OUT/"sampler-checkpoint.txt").write_text(cp)
    design=dict(fixtures={k:[str(p) for p in ps] for k,ps in splits.items()}, window=WINDOW,
                procedure="First four non-overlapping opportunities for each action in each match. Change a single turn away, or set aim and recheck the exact target for a return or cross. Hold through the kick for up to seven ticks. Resume genuine frozen Inkling decisions at every other tick. Evaluate up to six seconds or first stoppage. Select only repeatable increases in target receipts for passes (fewer losses for turns), no added losses for returns or turns, no worse goals either way, before re-testing full matches.")
    if (OUT/"design.json").exists(): assert json.loads((OUT/"design.json").read_text())==design
    else:save(OUT/"design.json",design)
    cache=DecisionCache(CACHE,"",cp.strip())
    try:
        for group,files in splits.items():
            result=report(collect(files,group,cache,OUT,__file__))
            save(OUT/(group+".json"),result)
            print(group,result,flush=True)
    finally:
        cache.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        run_engine(Path(sys.argv[2]),sys.argv[3])
    else:
        main()
