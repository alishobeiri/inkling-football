"""Replay recorded ground passes while varying only movement inputs before contact."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_pass_value_receivers import classify
from audit_short_pass_aim import observer
from compare_pass_roles_in_matches import OUT as PRIOR
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from pass_release_direction import near_passer
from replay_outlet_afterstates import files
from short_pass_projection import UNIT

OUT = PRIOR/"direction-at-contact"


def replay(job):
    stage, path = job
    api = observer()
    from football_loop import state
    g = load_match(path)
    [sample] = json.loads((PRIOR.parent/stage/path.name.replace("match-", "seed-")).read_text())["records"]
    tick = sample["tick"]
    with simulator_slot(), TemporaryDirectory() as tmp:
        env, keys, ids = setup(g, path)
        trace = Path(tmp)/"contact"
        try:
            obs = env.reset()[0]
            for row in g["decisions"][:tick]:
                obs = env.step(ids[row["action"]])[0][0]
            initial = state(obs, 12, g["features"])
            assert initial == g["decisions"][tick]["state"]
            snap = env.get_state()
            records = []
            for arm in sample["arms"]:
                if arm["kick"] == "h":continue
                env.set_state(snap)
                changes = []; states = [initial]; pending = True
                assert api.football_audit_open(bytes(trace)) == 0
                for i, key in enumerate(arm["buttons"][:65]):
                    s = states[-1]
                    pending = (pending and i <= 16 and near_passer(s, initial["active"])
                               and s["score"] == initial["score"])
                    if i >= 2 and pending and key in (*UNIT,"5") and key != arm["aim"]:
                        key = arm["aim"]
                        changes.append(i)
                    if i >= 2 and key not in (*UNIT,"5"):
                        pending = False
                    api.football_audit_step(i)
                    raw = env.step(ids[keys[key]])[0][0]
                    states.append(state(raw, 12, g["features"]))
                api.football_audit_open(None)
                records.append(dict(**classify(arm, states, trace.read_text().splitlines()), changes=changes))
        finally:
            api.football_audit_open(None)
            env.close()
    return dict(seed=g["seed"], tick=tick, options=records)


def main():
    jobs = [("fresh", p) for p in files("fresh")]
    jobs.extend(("roles_new", p) for p in sorted((PRIOR/"development/usual").glob("match-*.json")))
    before = {c["seed"]: c for c in json.loads((PRIOR/"receiver-audit.json").read_text())["cases"]}
    assert len(jobs) == len(before) == 60
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        cases = list(pool.map(replay, jobs))
    totals = {k: Counter() for k in ("usual", "hold")}
    changed = 0
    for case in cases:
        baseline = before[case["seed"]]; assert case["tick"] == baseline["tick"]
        arms = {(a["aim"], a["kick"]): a for a in baseline["options"]}
        for a in case["options"]:
            b = arms[a["aim"], a["kick"]]
            totals["usual"][b["outcome"]] += 1
            totals["hold"][a["outcome"]] += 1
            if a["changes"]:changed += 1
            else:assert all(a.get(k)==b.get(k) for k in ("actual","release","outcome"))
    save(OUT/"contact-test.json", dict(method="Replay four archived short or long ground pass actions from each state. Change movement to the requested heading while still near the passer, including loose-ball animation, up to 15 ticks after requesting the kick. Use the archived actions elsewhere. Outcomes use physical contact and the next four seconds of control.",positions=len(cases),changed=changed,counts=totals,cases=cases))
    print(changed,totals,flush=True)

if __name__=="__main__":main()
