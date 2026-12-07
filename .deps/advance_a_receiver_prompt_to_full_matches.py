"""Run the best replay-qualified hosted switch prompt through complete Hard matches."""
from time import sleep

from compare_clean_defenses import frozen_json
from evaluate_incoming_receiver_switch import OUT
from hard_evals import read
from match_store import save
from play_defensive_context_through_full_time import main as play


def main():
    designs = [("incoming-receiver",OUT,"replay-results.json"),("calibrated-receiver",OUT/"calibrated-switch","results.json")]
    frozen_json(OUT/"full-match-selection.json",dict(order=[r[0] for r in designs],
        method="Among prompts passing their independent eight-second replay gates, rank by public goals "
        "conceded, goal difference, regains, then opponent box entries. Prefer the simpler original "
        "forecast on ties. Play the winner through 40 complete public fixtures."))
    while not all((path/"decision.json").exists() for _,path,_ in designs):
        sleep(8)
    passed = []
    for trial,path,file in designs:
        result = read(path/"decision.json")
        if result["advance"]:
            record = read(path/file)["public"]
            values = record.get("groups",record.get("candidates"))[result["prompt"]]
            order = (values["goals_against"], -values["goals_for"], -values["stable_regain_by_8s"], values["their_box_entry"])
            passed.append((order,trial))
    if not passed:
        save(OUT/"full-match-decision.json",dict(selected=None))
        print("No receiver prompt passed both replay gates",flush=True)
        return
    selected = min(passed,key=lambda pair:pair[0])[1]
    save(OUT/"full-match-decision.json",dict(selected=selected))
    print("Entering full-match development",selected,flush=True)
    play(selected)


if __name__=="__main__":
    main()
