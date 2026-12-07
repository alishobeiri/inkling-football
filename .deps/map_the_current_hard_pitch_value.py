"""Map the frozen 28-second value of real open-play states from the established Hard policy."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from hard_evals import ROOT, check, identity, read, signature, verified_game
from learn_pass_value_from_the_position_after_two_seconds import OUT as MODEL, REST, predict_pair, view
from match_store import save
from shot_preparation import metres


OUT = ROOT / "runs/charts/hard-pitch-value-28s.json"
NX, NY = 10, 5
HALF_X, HALF_Y = 54.4, 35.112


def matches():
    showcase = ROOT / "runs/showcase"
    selection = read(showcase / "selection.json")
    original, *later = read(ROOT / selection["source"])["cohorts"]
    jobs = []
    for block in read(ROOT / original)["blocks"]:
        folder = ROOT / block["folder"]
        check(signature(folder / "verified-decisions.json") == block["proof_sha256"], "Changed match verification")
        jobs.extend((folder, m["seed"], m["score"]) for m in block["games"])
    for report in later:
        p = ROOT / report
        folders = {f.name:f.parent for f in p.parent.glob("confirmation*/*/current/match-*.json")}
        folders.update({f.name:f.parent for f in p.parent.glob("confirmation-batch-*/current/match-*.json")})
        for m in read(p)["fixtures"]:
            jobs.append((folders[f"match-{m['seed']}.json"], m["seed"], m["current"]))
    check(all(identity(f) == selection["identity"] for f in {j[0] for j in jobs}), "Mixed policy")
    seeds = {s for _,s,_ in jobs}
    fit = {int(f.stem[6:]) for f in (MODEL / "train").glob("match-*.npz")}
    check(len(seeds) == len(jobs) == selection["matches"] and len(fit) == 120 and not seeds & fit, "Overlapping matches")
    return jobs


@lru_cache(maxsize=1)
def heads():
    return read(MODEL / "models.json")["after_two_seconds"]


def scan(job):
    folder, seed, score = job
    game = verified_game(folder, seed)
    check(game["score"] == score, "Final score disagrees with the release ledger")
    states = [r["state"] for r in game["decisions"]] + [game["final_state"]]
    cells, vectors, outcomes = [], [], []
    for t in range(seed % 10, len(states) - REST, 10):
        s = states[t]
        side = s["possession"][0]
        if s["mode"] != "normal" or side not in (0,1):
            continue
        x, y = metres(s["ball"])
        if abs(x) > HALF_X or abs(y) > HALF_Y:
            continue
        col = min(NX-1, int((x + HALF_X) / (2*HALF_X) * NX))
        row = min(NY-1, int((y + HALF_Y) / (2*HALF_Y) * NY))
        cells.append((side, row, col))
        vectors.append(view(s))
        outcomes.append(np.subtract(states[t+REST]["score"], s["score"]))
    counts = np.zeros((2, NY, NX, 5))
    if cells:
        predicted = predict_pair(np.asarray(vectors), heads(), np.ones(len(vectors)))
        data = np.column_stack((np.ones(len(cells)), predicted, outcomes))
        np.add.at(counts, tuple(np.asarray(cells).T), data)
    return counts


def main():
    jobs = matches()
    with ProcessPoolExecutor(4) as pool:
        by_match = np.stack(list(pool.map(scan, jobs)))
    totals = by_match.sum(axis=0)
    support = (by_match[...,0] > 0).sum(axis=0)
    usable = (support >= 5) & (totals[...,0] >= 20)
    save(OUT, dict(model=str((MODEL/"models.json").relative_to(ROOT)), model_sha256=signature(MODEL/"models.json"),
        train_matches=120, matches=len(jobs), states=int(totals[...,0].sum()), seconds=REST/10,
        sample="One open-play observation per second with a team in possession and a full horizon remaining.",
        pitch_metres=[2*HALF_X,2*HALF_Y], minimum_matches=5, minimum_samples=20, shown=usable.tolist(),
        columns=["states","predicted_for","predicted_against","observed_for","observed_against"],
        totals=totals.tolist(), distinct_matches=support.tolist()))
    print(OUT, int(totals[...,0].sum()), "states,", int(usable.sum()), "supported cells", flush=True)


if __name__ == "__main__":
    main()
