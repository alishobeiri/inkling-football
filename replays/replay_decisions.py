"""Compare a coached Inkling policy on the same recorded positions and original action history."""

import argparse
import fcntl
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from hosted_inkling import HostedInkling, MODEL
from match_store import digest, load_match, save
from player_context import KEY_TO_ACTION, KEY_VIEWS, REACTIVE_VIEW, bearing, messages_at, system_prompt


def examples(game):
    def example(label, index, trace):
        row = trace["decisions"][index]
        state = row["state"]
        me = state["ours"][state["active"]]
        team, owner = state["possession"]
        phase = ("loose" if team < 0 else "defending" if team == 1 else
                 "carrying" if state["active"] == owner else "supporting")
        messages = messages_at(trace, index)
        metadata = dict(id=label, frame=row["frame"], original_key=row["reply"], original_action=row["action"],
                        phase=phase, ball_bearing=bearing(state["ball"], me), held=state["sticky"],
                        prompt_sha256=digest(json.dumps(messages, ensure_ascii=False, separators=(",", ":"))))
        return metadata, messages

    for index, row in enumerate(game["decisions"]):
        yield example(str(row["frame"]), index, game)

    # Choose an open-play position with room for all four ball placements.
    def space(index):
        state = game["decisions"][index]["state"]
        me = state["ours"][state["active"]]
        others = state["theirs"] + [p for i, p in enumerate(state["ours"]) if i != state["active"]]
        return min(1 - abs(me[0]), 0.42 - abs(me[1]), *(math.dist(p, me) for p in others))
    eligible = [i for i, row in enumerate(game["decisions"]) if i >= 3 and
                row["state"]["mode"] == "normal" and space(i) > .05]
    if not eligible:
        return
    index = max(eligible, key=space)
    for side, dx, dy in (("left", -.05, 0), ("right", .05, 0), ("top", 0, -.05), ("bottom", 0, .05)):
        probe = deepcopy(game)
        state = probe["decisions"][index]["state"]
        x, y = state["ours"][state["active"]]
        state.update(ball=[round(x + dx, 3), round(y + dy, 3), .111], ball_direction=[0, 0, 0], possession=[-1, -1])
        yield example("probe-" + side, index, probe)


def replay(cases, ledger, count=1, temperature=0):
    expected = {m["id"]: m for m, _ in cases}
    previous = {}
    ledger.seek(0)
    while line := ledger.readline():
        if not line.endswith(b"\n"):
            ledger.truncate(ledger.tell() - len(line))
            break
        row = json.loads(line)
        metadata = expected.get(row["id"])
        if (not metadata or row["model"] != MODEL or any(row[k] != v for k, v in metadata.items())
                or row.get("count", 1) != count or row.get("temperature", 0) != temperature):
            raise ValueError("Saved decisions belong to a different replay")
        if row["id"] in previous:
            raise ValueError(f"Duplicate saved decision {row['id']}")
        previous[row["id"]] = row
    pending = [(m, p) for m, p in cases if m["id"] not in previous]
    if pending:
        client = HostedInkling()
        def predict(case):
            meta, prompt = case
            if count > 1 or temperature > 0:
                keys = client.sample_keys(prompt, count, temperature)
                return dict(**meta, model=MODEL, count=count, temperature=temperature, keys=keys)
            return dict(**meta, **client.choose(prompt))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(predict, pending):
                ledger.write((json.dumps(result, separators=(",", ":")) + "\n").encode())
                ledger.flush()
                previous[result["id"]] = result
    return [previous[m["id"]] for m, _ in cases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline run directory")
    parser.add_argument("tactics", type=Path)
    parser.add_argument("output", type=Path, help="Output JSONL, resumable against identical prompts")
    parser.add_argument("--samples", type=int, default=1, help="Number of independent one-token draws for each prompt")
    parser.add_argument("--temperature", type=float, default=0)
    args = parser.parse_args()
    if args.samples < 1 or args.temperature < 0:
        parser.error("Use positive sample count and nonnegative temperature.")
    config = json.loads((args.baseline / "config.json").read_text())
    game = load_match(args.baseline / "round-01/match-01.json")
    if game["view"] not in KEY_VIEWS:
        parser.error("Choose a match recorded with single-key actions so the original replies can be replayed.")
    game.update(view=REACTIVE_VIEW, system_prompt=system_prompt(REACTIVE_VIEW, config["scenario"], config["interval"],
                                                                args.tactics.read_text().strip()))
    cases = list(examples(game))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a+b") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        rows = replay(cases, ledger, args.samples, args.temperature)
    real = [r for r in rows if not r["id"].startswith("probe-")]
    loose = [r for r in real if r["phase"] == "loose"]
    if args.samples > 1 or args.temperature > 0:
        counts = Counter(KEY_TO_ACTION.get(k,"invalid") for r in real for k in r["keys"])
        summary = dict(model=MODEL, temperature=args.temperature, positions=len(real), samples_per_position=args.samples,
                       differing_positions=sum(len(set(r["keys"]))>1 for r in real), actions=dict(counts),
                       towards_loose_ball=sum(r["ball_bearing"].startswith(KEY_TO_ACTION.get(k,"invalid")+" [")
                                              for r in loose for k in r["keys"]),
                       loose_ball_draws=len(loose)*args.samples,
                       probes={r["id"]:r["keys"] for r in rows if r["id"].startswith("probe-")})
        save(args.output.with_suffix(".summary.json"),summary)
        print(json.dumps(summary,indent=2))
        return
    summary = dict(model=MODEL, temperature=0, decisions=len(real),
                   original=dict(Counter(r["original_action"] for r in real)),
                   replay=dict(Counter(r["action"] for r in real)),
                   changed=sum(r["original_key"] != r["key"] for r in real),
                   restricted=sum(r["restricted"] for r in rows),
                   toward_loose_ball=dict(total=len(loose),
                       original=sum(r["ball_bearing"].startswith(r["original_action"] + " [") for r in loose),
                       replay=sum(r["ball_bearing"].startswith(r["action"] + " [") for r in loose)),
                   by_phase={phase: dict(Counter(r["action"] for r in real if r["phase"] == phase))
                             for phase in sorted({r["phase"] for r in real})},
                   controlled_probes={r["id"]: dict(frame=r["frame"], bearing=r["ball_bearing"], action=r["action"])
                                      for r in rows if r["id"].startswith("probe-")})
    save(args.output.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
