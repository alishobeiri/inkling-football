"""Freeze separate public and archived first-touch exams for the reusable prompt scorer."""
from pathlib import Path
import sys

from hard_evals import ROOT, TRIALS, check, read, signature, verified_game
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX


STUDY = TRIALS/"defender-trailing-ball-v1/scoreless-first-touch-outlet"
PACKS = {name:STUDY/"replay-pack"/name for name in ("public","archived")}
TASK = "carry or pass after a regain"


def turnover_counts(outcomes, usual, choice):
    losses = {k:v["lost_3s"] for k,v in outcomes.items()}
    sensitive = len(set(losses.values()))>1
    return dict(both_lost=all(losses.values()), sensitive=sensitive, chosen_safe=sensitive and not losses[choice],
                prevented=losses[usual] and not losses[choice], introduced=not losses[usual] and losses[choice])


def build(name):
    sys.path.insert(0,str(ROOT/".deps"))
    from compare_clean_defenses import frozen_json
    from test_scoreless_regain_first_action import SYSTEM, cases

    paths = [Path(f) for f in read(STUDY/"design.json")["fixtures"][name]]
    situations, outcomes, recorded = [], {}, {}
    for path in paths:
        seed = int(path.stem[6:])
        game = verified_game(path.parent,seed)
        opens = list(cases(game))
        src = STUDY/name/f"seed-{seed}.json"
        rs = read(src)["records"]
        check(len(opens)==len(rs)<=1,"Different first eligible regain")
        for (tick,_,text,_,tag),r in zip(opens,rs,strict=True):
            check((r["seed"],r["tick"])==(seed,tick) and set(tag["options"])==set(r["arms"]),
                  "Different replay position or buttons")
            usual = r["choices"]["usual"]
            check(r["arms"][usual]["buttons"]=="".join(row["reply"] for row in game["decisions"][tick:tick+80]),
                  "Original continuation differs from match")
            check(all(len(a["buttons"])==80 and a["buttons"][0]==k and a["end"] for k,a in r["arms"].items()),
                  "Incomplete eight-second native alternatives")
            key = f"regain-{seed}-{tick}"
            situations.append(dict(id=key, task=TASK, system=SYSTEM.removesuffix(BALANCED_SUFFIX)+MENU_SUFFIX,
                                   observation=text,buttons=tag["options"],seed=seed,tick=tick))
            outcomes[key] = dict(usual=usual,source=str(src.relative_to(ROOT)),outcomes={k:a["outcomes"] for k,a in r["arms"].items()})
            recorded[key] = r["choices"]["hosted"]
    check(len(situations)==len(outcomes)==len(recorded)==read(STUDY/"results.json")[name]["situations"],
          "Incomplete regain pack")
    dest = PACKS[name]
    dest.mkdir(parents=True,exist_ok=True)
    for file,obj in (("situations",situations),("outcomes",outcomes),("recorded-choices",recorded)):
        frozen_json(dest/(file+".json"),obj)
    frozen_json(dest/"manifest.json",{n:signature(dest/(n+".json")) for n in ("situations","outcomes")})
    print(f"{name}: {len(situations)} first-touch situations")
