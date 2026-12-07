"""Grade a press only when the selected defender is on course to reach the carrier."""
from collections import Counter
from math import dist
from pathlib import Path
from time import sleep

from compare_clean_defenses import frozen_json
from hard_decision_opportunities import SOURCE
from hard_evals import check, read, signature
from match_store import save
from short_pass_projection import projected
from trace_the_sprint_players_matches import OUT as TRACES, load, trace_path


PARENT = SOURCE / "unopposed-carrier"
OUT = PARENT / "reachable-press"


def reachable(s, e):
    point = projected(s,"theirs",e["carrier"],6)
    distance, choice = min((dist(projected(s,"ours",e[i],6),point),k)
                           for i,k in (("active","controlled"),("other","teammate")))
    return choice if distance <= 2 else "usual"


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),source=signature(PARENT/"design.json"),
        method="Exploratory public filter following inspection of the press outcomes. Compare the two "
        "outfield defenders named in the prompt at the carrier's projected position in 0.6 seconds. Use "
        "Inkling's proposed press only when it selects the closer defender and he is projected within two "
        "metres. Otherwise keep the previously chosen control. Reuse the exact original press and release "
        "replays. Grade the frozen filter on all 60 separate archived matches. Require reduced shots with "
        "at least as many secure regains, no more goals against and at least three affected fixtures."))
    for group, paths in read(TRACES/"design.json")["fixtures"].items():
        while not (PARENT/(group+"-result.json")).exists():
            sleep(5)
        choices = {(r["seed"],r["tick"]):r["choice"] for r in read(PARENT/(group+"-choices.json"))}
        arms = {k:Counter() for k in ("usual","original_press_choice","reachable_chosen")}
        changed = set()
        examples = []
        for path in paths:
            p = Path(path)
            packet = read(PARENT/group/p.name)
            if not packet["events"]:
                continue
            trace = load(trace_path(group,p))
            for e in packet["events"]:
                tick = e["tick"]
                choice = choices.pop((packet["seed"],tick))
                possible = reachable(trace["states"][tick],e)
                chosen = choice if possible==choice else "usual"
                if chosen in ("teammate","controlled"):
                    changed.add(packet["seed"])
                    examples.append(dict(seed=packet["seed"],tick=tick,selected=choice))
                for label, k in (("usual","usual"),("original_press_choice",choice),("reachable_chosen",chosen)):
                    a=e["arms"][k]
                    arms[label].update(events=1,press=k in ("teammate","controlled"),shots=a["shot"],
                                       conceded=a["conceded"],scored=a["scored"],secure_regains=a["regain"] is not None)
        a,b=arms["usual"],arms["reachable_chosen"]
        check(not choices and a["events"]==read(PARENT/(group+"-result.json"))["events"],"Different central runs")
        passed=(len(changed)>=3 and b["shots"]<a["shots"] and b["conceded"]<=a["conceded"]
                and b["secure_regains"]>=a["secure_regains"] and b["scored"]>=a["scored"])
        result=dict(matches=len(paths),changed_matches=len(changed),arms=arms,changed=examples,passed=passed)
        save(OUT/(group+"-result.json"),result)
        print(group,arms,passed,flush=True)


if __name__=="__main__":
    main()
