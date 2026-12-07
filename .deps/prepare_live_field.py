"""Extract short descriptions of the actual field, paired with the teacher's native key."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from live_field_context import TACTICS, describe
from match_store import save
from player_context import ACTION_KEYS, system_prompt

RUN=ROOT/"runs/tinker-imitation"


def collect(paths):
    result=defaultdict(Counter)
    for path in paths:
        with np.load(path) as data:
            fields=data["fields"].tolist()
            for x,y in zip(data["x"],data["y"]):
                result[describe(dict(zip(fields,x.tolist())))][ACTION_KEYS[y]]+=1
    return result


if __name__=="__main__":
    folder=RUN/"live-field"
    folder.mkdir(exist_ok=True)
    split=json.loads((ROOT/"runs/training-reference/tamakeri-medium/imitation-split.json").read_text())
    original=lambda seeds:[RUN/"observations"/f"seed-{s}.npz" for s in seeds]
    development=original(split["training"])+sorted((RUN/"corrections").glob("seed-*.npz"))
    assert len(development)==40
    training=collect(development)
    validation=collect(original(split["validation"]))
    total=sum(sum(c.values()) for c in validation.values())
    seen=sum(sum(c.values()) for text,c in validation.items() if text in training)
    matched=sum(c.get(training[text].most_common(1)[0][0],0) for text,c in validation.items() if text in training)
    # Give important but infrequent kick and release decisions some representation.
    # Within each button, sample actual observed football situations proportional to frequency.
    rng=random.Random(451)
    options=defaultdict(list)
    for text,counts in training.items():
        for key,n in counts.items():
            options[key].append((text,n))
    counts={key:sum(n for _,n in cases) for key,cases in options.items()}
    steps=sum(counts.values())
    system=system_prompt(12,"11_vs_11_stochastic",1,TACTICS)
    size=16384
    keys=rng.choices(list(counts),weights=[.82*counts[k]/steps+.18/len(counts) for k in counts],k=size)
    examples=[]
    for key,n in Counter(keys).items():
        texts,weights=zip(*options[key])
        examples.extend([[{"role":"system","content":system},{"role":"user","content":text},
                          {"role":"assistant","content":key}] for text in rng.choices(texts,weights=weights,k=n)])
    rng.shuffle(examples)
    save(folder/"examples.json",examples)
    save(folder/"features.json",dict(live_field=True))
    (folder/"tactics.txt").write_text(TACTICS+"\n")
    save(folder/"demonstration-audit.json",dict(training_seeds=[int(p.stem[5:]) for p in development],
         validation_seeds=split["validation"],training_ticks=steps,validation_ticks=total,
         training_contexts=len(training),validation_contexts=len(validation),
         seen_validation_ticks=seen,most_common_matches_on_seen=matched,
         sampling_action_histogram=Counter(keys),training_action_histogram=counts))
    print(len(training),len(validation),seen/total,matched/total,flush=True)
