"""Locate actual open-play pass recipients and count goals in the next 30 seconds."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_short_pass_aim import observer
from compare_first_touch_race import OUT as RACE
from compare_pass_and_touch_together import OUT as COMBINED
from compare_pass_roles_in_matches import BASE, OUT as ROLES
from compare_regain_first_headings import OUT as FIRST
from compare_two_release_routes import OUT as RELEASE, PREVIOUS
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match, save
from player_context import ROLES as ROLE_NAMES
from player_pass_value import family
from probe_contested_sprint import OUT as SPRINT
from qualify_inkling import SCENARIOS
from replay_outlet_afterstates import files
from shot_preparation import metres
from test_pass_value_by_receiver import OUT as TABLE

OUT = TABLE / "actual-receipts"


def games():
    folders = [files("fresh")[0].parent, ROLES / "development/usual", RELEASE / "confirmation/usual",
               RELEASE / "official-reference", PREVIOUS / "development/usual", COMBINED / "development/usual",
               SPRINT / "full-matches/confirmation/usual", FIRST / "development/usual", RACE / "development/usual",
               FIRST / "confirmation/usual"]
    matches = {}
    for folder in folders:
        for filename in ("features.json", "tactics.txt", "sampler-checkpoint.txt"):
            assert (folder / filename).read_bytes() == (BASE / filename).read_bytes()
        assert json.loads((folder / "settings.json").read_text())["scenario"] == SCENARIOS["medium"]
        for path in sorted(folder.glob("match-*.json")):
            matches.setdefault(path.name, path)
    return sorted(matches.values(), key=lambda p: int(p.stem.split("-")[-1]))


def collect(path, output=OUT):
    dest = output / path.name.replace("match-", "seed-")
    if dest.is_file():
        return json.loads(dest.read_text())
    api = observer()
    from football_loop import state
    g = load_match(path)
    rows = g["decisions"]
    states = [r["state"] for r in rows] + [g["final_state"]]
    with TemporaryDirectory() as tmp, simulator_slot():
        env, keys, ids = setup(g, path)
        trace = Path(tmp) / "contacts"
        try:
            env.reset()
            assert api.football_audit_open(bytes(trace)) == 0
            for t, row in enumerate(rows):
                api.football_audit_step(t)
                obs, _, done, _ = env.step(ids[row["action"]])
                if t % 100 == 0 or done:
                    assert state(obs[0], 12, g["features"]) == states[t+1]
            assert done
            api.football_audit_open(None)
            touches = [line.split() for line in trace.read_text().splitlines() if line.startswith("T ")]
        finally:
            api.football_audit_open(None)
            env.close()
    releases = [(int(v[1]), int(v[4])) for v in touches if v[3] == "0" and v[6] == "0" and v[5] in ("4","5","6")]
    counts = Counter()
    receipts = []
    for j, (tick, passer) in enumerate(releases):
        if states[tick]["mode"] != "normal" or tick + 340 >= len(states):
            continue
        counts["eligible_passes"] += 1
        next_release = releases[j+1][0] if j+1 < len(releases) else len(states)
        result = "unresolved"
        for t in range(tick+1, min(tick+40, next_release)+1):
            s = states[t]
            if s["mode"] != "normal" or s["score"] != states[tick]["score"]:
                result = "stoppage"
                break
            side, n = s["possession"]
            if side == 1:
                result = "intercepted"
                break
            if side == 0 and n != passer:
                x, y = metres(s["ours"][n])
                role = s["ours_roles"][n]
                gf, ga = [states[t+300]["score"][k]-s["score"][k] for k in (0,1)]
                receipts.append(dict(seed=g["seed"], tick=t, shirt=n, role=ROLE_NAMES[role], family=family(role),
                                     x=x, y=y, scored=gf, conceded=ga))
                result = "received"
                break
        counts[result] += 1
    assert len(receipts) == len({r["tick"] for r in receipts})
    record = dict(seed=g["seed"], counts=counts, receipts=receipts)
    save(dest, record)
    return record


def build():
    OUT.mkdir(exist_ok=True)
    paths = games()
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(collect, paths))
    counts = sum((Counter(r["counts"]) for r in results), Counter())
    cells = defaultdict(list)
    individual = defaultdict(list)
    shirt_roles = defaultdict(set)
    for match in results:
        for r in match["receipts"]:
            x, y = r["x"], r["y"]
            ix, iy = int(x >= -18.1) + int(x >= 18.1), int(y >= -11) + int(y >= 11)
            cells[r["family"], ix, iy].append(r)
            individual[r["shirt"], ix, iy].append(r)
            shirt_roles[r["shirt"]].add(r["role"])
    def summarize(cells, label):
        return [{label: key, "ix": ix, "iy": iy, "receipts":len(rs), "matches":len({r["seed"] for r in rs}),
                 "scored":sum(r["scored"] for r in rs), "conceded":sum(r["conceded"] for r in rs)}
                for (key, ix, iy), rs in sorted(cells.items())]
    assert len(shirt_roles)==11 and all(len(roles)==1 for roles in shirt_roles.values())
    save(OUT / "map.json", dict(matches=len(paths), counts=counts, cells=summarize(cells, "role"),
        players=summarize(individual,"shirt"), shirt_roles={n:next(iter(v)) for n,v in shirt_roles.items()},
        method="Verified native open-play short, long ground and lofted pass contacts; first different teammate controlling within four seconds, before opponent control, a restart or the next team kick. Leave a full 30 seconds following reception. Count all subsequent goals during that window. Windows can overlap. Coordinates are the teammate's actual position on receipt."))
    print(len(paths), counts, flush=True)


if __name__ == "__main__":
    build()
