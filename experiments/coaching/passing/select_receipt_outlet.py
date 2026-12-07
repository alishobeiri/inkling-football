"""Apply the published match and replication criteria and save the selected hard player."""
import json

from compare_clean_defenses import frozen_json
from match_store import save
from measure_hard_first_touch import summarize
from measure_reactive_outlet_matches import measure
from qualify_inkling import file_hash
from replicate_receipt_outlet import OUT, SEEDS
from test_nil_nil_outlet import OUT as NIL, prepare
from test_receipt_outlet_matches import STUDY, player


def read(path):
    return json.loads(path.read_text())


def run():
    root=STUDY.parent.parent
    results = {m: STUDY/(m+"-results.json") for m in ("geometry","coached","learned","rl")}
    results.update({"nil-"+m: NIL/(m+"-results.json") for m in ("scoreless","coached")})
    selected = None
    rankings = {}
    evidence = {}
    for mode, path in results.items():
        first = read(path)
        entry=dict(screen=first["summary"]["stats"],screen_passed=first["passed"],
                   comparison=str(path.relative_to(root)))
        evidence[mode]=entry
        if not first["passed"]:
            continue
        output = OUT/(mode+"-results.json")
        if not output.exists():
            measure(mode,OUT,{"fresh":SEEDS},mode.startswith("nil-"))
        repeat=read(output)
        assert {p["seed"] for p in first["matches"]}.isdisjoint(SEEDS)
        combined=summarize(first["matches"]+repeat["matches"])
        rep=repeat["summary"]
        old,new=rep["stats"]["usual"],rep["stats"]["touch"]
        a,b=combined["stats"]["usual"],combined["stats"]["touch"]
        passed=(new["goals_against"]<=old["goals_against"] and new["wins"]>=old["wins"]
                and new["clean_wins"]>=old["clean_wins"]
                and (rep["paired"]["goal_margin_delta"]>0 or new["clean_wins"]>old["clean_wins"])
                and b["goals_for"]>=.95*a["goals_for"])
        entry.update(replication=str(output.relative_to(root)),replication_stats=rep["stats"],
                     replication_paired=rep["paired"],all_sixty=combined,replication_passed=passed)
        if passed:
            rankings[mode]=(rep["paired"]["goal_margin_delta"],rep["paired"]["delta_clean_wins"],
                            -rep["paired"]["delta_goals_against"])
    if rankings:
        selected=max(rankings,key=rankings.get)
    incumbent = player("usual")
    frozen = (prepare(selected.removeprefix("nil-")) if selected and selected.startswith("nil-")
              else player(selected or "usual"))
    previous = root/"selection.json"
    if selected and not (STUDY/"previous-selection.json").exists():
        previous_value=read(previous)
        assert (root/previous_value["player"]).resolve()==incumbent.resolve()
        frozen_json(STUDY/"previous-selection.json",previous_value)
    outcome=dict(selected=selected or "usual",player=str(frozen.relative_to(root)),
                 feature_sha256=file_hash(frozen/"features.json"),results=evidence,
                 method="Full hard games. Same seeds in each head-to-head comparison. Forty screen fixtures plus twenty untouched "
                        "replication fixtures for passing policies. Intervals resample complete paired games. The selected policy "
                        "still needs a new independent qualification for consecutive clean wins.",
                 coaching={"astra":str((STUDY/"coaching/astra.txt").relative_to(root)),
                           "fable":str((STUDY/"coaching/fable.txt").relative_to(root))},
                 relay="Own-half first-touch comparison. Inkling chooses between the original movement and a ground pass.",
                 served_rl_check=str((STUDY/"adapter/held-served.json").relative_to(root)))
    save(STUDY/"selection.json",outcome)
    if selected:
        history=read(STUDY/"previous-selection.json")
        current=read(previous)
        assert current["player"] in (history["player"],outcome["player"])
        decision=dict(history,player=outcome["player"],feature_sha256=outcome["feature_sha256"],
                      selected=f"first-touch outlet ({selected}); trained defensive menu while trailing",
                      reason="Passed the frozen forty-match screen and independent twenty-match replication against the prior hard player.",
                      paired_report=str((STUDY/"selection.json").relative_to(root)),
                      previous_selection=str((STUDY/"previous-selection.json").relative_to(root)),
                      next_target="Increase clean wins on independent hard fixtures and prevent the remaining own-half turnovers.")
        if selected=="rl":
            weights=next((STUDY/"adapter/local-weights").rglob("adapter_model.safetensors"))
            decision.update(outlet_weights=str(weights.relative_to(root)),outlet_weights_sha256=file_hash(weights))
        save(previous,decision)
    print("Selected",outcome["selected"],{m:(v["screen_passed"],v.get("replication_passed")) for m,v in evidence.items()},flush=True)


if __name__=="__main__":
    run()
