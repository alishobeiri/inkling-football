"""Print the receiver ranking from a stored match decision or an observed state."""
import argparse
import json
from pathlib import Path

from match_store import load_match
from outlet_value import decision_text, format_ranking, ranking

MODEL = (Path(__file__).resolve().parent / "runs/hard-development/offside-attempt-risk/"
         "lead-aware-short-passes/native-concessions/compare-teammates-before-the-pass/"
         "outlet-value/selected-model.json")
TABLE = MODEL.parent/"early-field-value/matched-returns/table.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path, help="Match archive or JSON containing an observed state")
    parser.add_argument("--frame", type=int, help="Exact native decision frame in a match archive")
    parser.add_argument("--model", type=Path, help="Optional fitted model or measured pass table")
    parser.add_argument("--horizon", choices=(10,30), type=int, default=10,
                        help="Forecast horizon in simulator seconds with the default model")
    parser.add_argument("--prompt", action="store_true", help="Print the compact action choices for Inkling")
    args = parser.parse_args()
    if args.frame is None:
        document = json.loads(args.observation.read_text())
        state = document.get("state", document)
        if "ball" not in state:
            parser.error("Specify --frame for a match archive.")
    else:
        match = load_match(args.observation)
        row = next((r for r in match["decisions"] if r["frame"] == args.frame), None)
        if row is None:
            parser.error("There is no decision at that frame.")
        state = row["state"]
    if "ours_direction" not in state or "theirs_direction" not in state:
        parser.error("The observation must contain team movement vectors.")
    path = args.model or (TABLE if args.horizon==30 else MODEL)
    spec = json.loads(path.read_text())
    if spec.get("role_position_version")==1 or "zones" in spec or "goals_for" in spec.get("model",{}):
        if spec.get("role_position_version")==1:
            from measured_pass_value import rank_with_players
            values=rank_with_players(state,spec);seconds=30
        elif "zones" in spec:
            from measured_pass_value import rank
            values=rank(state,spec);seconds=30
        else:
            from pass_action_value import rank_passes
            values=rank_passes(state,spec["model"]);seconds=10
        if not values:
            print("No eligible pass at this decision.")
            return
        names={"p":"short","l":"long ground","h":"lob"}
        value_key = "value"
        if spec.get("role_position_version") == 1:
            value_key = "advantage"
            print("Estimated extra net goals per 100 attempts over 30 simulator seconds, relative to the nearest short pass. Aim first, then kick.")
        else:
            print(f"Expected net goals per 100 attempts over {seconds} simulator seconds. Aim first, then kick.")
        for i,r in enumerate(values,1):
            extra=" | projected offside risk" if r["offside_risk"] else ""
            receiver=f" ({r['receiver']})" if "receiver" in r else ""
            print(f"{i}. {r[value_key]:+.1f}  #{r['shirt']}{receiver}  {names[r['kick']]}  [{r['aim']} then {r['kick']}]{extra}")
        return
    model = spec["model"]
    ranks = ranking(state, model)
    if not ranks:
        print("No eligible short ground outlet at this decision.")
        return
    if args.prompt:
        print(decision_text(state, ranks))
    else:
        print("Short ground outlets | next 10 s | value = net goals per 100 attempts")
        print(format_ranking(ranks))


if __name__ == "__main__":
    main()
