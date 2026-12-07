"""Verify the first changed receiver decision in matched full games while both states still agree."""
from collections import Counter
from pathlib import Path
import sys

from match_store import load_match,save
from phase_controls import keys_for,options
from player_context import messages_at
from recovery_danger import eligible
from recovery_sequence import start_of_recovery
from sampling_protocol import displayed_keys


def compare(stage):
    counts=Counter()
    examples=[]
    for f in sorted((stage/"targeted").glob("match-*.json")):
        if not (stage/"regular"/f.name).exists():
            continue
        candidate,baseline=load_match(f),load_match(stage/"regular"/f.name)
        cfg=candidate["features"]["recovery_sequence"]
        counts.update(matches=1)
        for i,(a,b) in enumerate(zip(candidate["decisions"],baseline["decisions"])):
            assert a["state"]==b["state"]
            if a["reply"]==b["reply"]:
                continue
            assert eligible(candidate["decisions"],i,cfg)
            start=start_of_recovery(candidate["decisions"],i)
            prompt=messages_at(candidate,i)
            assert prompt==messages_at(dict(candidate,decisions=candidate["decisions"][:i+1]),i)
            assert prompt[0]["content"]==cfg["system"]
            assert a["reply"] in displayed_keys(prompt[1]["content"],keys_for(*options(candidate["features"])))
            who=candidate["decisions"][start]["state"]["active"]
            counts.update(changed_matches=1,already_switched=a["state"]["active"]!=who,
                          ball_loose=a["state"]["possession"][0]==-1)
            examples.append(dict(seed=candidate["seed"],tick=i,start=start,ball_winner=who,
                                 active=a["state"]["active"],possession=a["state"]["possession"],
                                 old_button=b["reply"],new_button=a["reply"],new_observation=prompt[1]["content"],
                                 old_observation=messages_at(baseline,i)[1]["content"],
                                 old_score=baseline["score"],new_score=candidate["score"]))
            break
        else:
            assert candidate["final_state"]==baseline["final_state"]
    return dict(counts=counts,examples=examples)


if __name__=="__main__":
    stage=Path(sys.argv[1])
    result=compare(stage)
    save(stage/"first-changed-decision.json",result)
    print(result["counts"],flush=True)
