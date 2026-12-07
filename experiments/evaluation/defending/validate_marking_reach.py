"""Check whether a defender should step out only for a mark reachable within roughly a second."""
from collections import Counter
import json
import sys

from branch_guard_receiver import PLAYERS
from match_store import save


def compare(stage):
    results={m:Counter() for m in ("usual","nine","any","near")}
    files=sorted((PLAYERS/stage).glob("seed-*.json"))
    expected=40 if stage=="players-development" else 60
    assert len(files)==expected
    for f in files:
        for case in json.loads(f.read_text())["records"]:
            for mode,c in results.items():
                source=("any" if case["gap"]<=6.5 and case["lane"]>=2.5 else "usual") if mode=="near" else mode
                v=case["outcomes"][source]
                c.update(cases=1,**{k:v[k] for k in ("gf","ga","regained","box","changed")})
                if v["target"] is not None:
                    c[f"marked_{v['target']}"]+=1
    return results


if __name__=="__main__":
    d=PLAYERS/"reachable"
    d.mkdir(exist_ok=True)
    if sys.argv[1]=="develop":
        save(d/"design.json",dict(source="players-development",verification="players-score-confirmation",
            rule="Use the same top-ranked runner and movement only if the defender is within 6.5 m "
                 "and the passing lane has at least 2.5 m of clearance from our other players. "
                 "Otherwise resume usual play. These cutoffs were set after inspecting the development "
                 "outcomes. Verify on sixty independent matches. Require fewer concessions and no fewer "
                 "goals scored than both usual play and #9-only play, and no more concessions than unrestricted marking."))
        result=compare("players-development")
        save(d/"development.json",result)
    elif sys.argv[1]=="confirm":
        assert (d/"design.json").is_file()
        result=compare("players-score-confirmation")
        passed=(result["near"]["ga"]<=result["any"]["ga"] and
                all(result["near"]["ga"]<result[m]["ga"] and result["near"]["gf"]>=result[m]["gf"] for m in ("usual","nine")))
        save(d/"confirmation.json",dict(passed=passed,totals=result))
    else:
        raise ValueError(sys.argv[1])
    print({m:[c[k] for k in ("cases","ga","gf","box","regained","changed")] for m,c in result.items()})
