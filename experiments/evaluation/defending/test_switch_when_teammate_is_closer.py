"""Test a two-action switch prompt only when another defender is at least two metres closer."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from compare_clean_defenses import frozen_json
from hard_danger_receipt_evals import fixture
from hard_danger_receipt_pack import STUDY, SYSTEM, observation
from hard_evals import CACHE, TRIALS, check, identity, read, signature, verified_game
from hard_replay_evals import available_text
from match_store import save
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX


CURRENT = TRIALS/"defender-trailing-ball-v1"
OUT = STUDY/"danger-receipts/closer-teammate"
PROMPT = SYSTEM.removesuffix(MENU_SUFFIX) + (
    " Consider a handover when a teammate can reach the receiver sooner. Switching lets the game pick "
    "another defender. Consider whether your current player needs to preserve the line." + BALANCED_SUFFIX)


def sources():
    public = [STUDY/f"screen-{i}/challenger"/f"match-{s}.json"
              for i,block in enumerate(read(STUDY/"design.json")["screen"],1) for s in block]
    held = [Path(f) for f in read(CURRENT/"learned-goalward-exits/design.json")["fixtures"]["held"]]
    check(len(public)==40 and len(held)==60 and len({p.stem for p in public+held})==100,"Overlapping fixtures")
    check(all(identity(d)==identity(CURRENT/"players/current") for d in {p.parent for p in held}),"Changed archived player")
    return dict(public=public,archived=held)


def native():
    paths = sources()
    dest = OUT/"archive-replays"
    dest.mkdir(parents=True,exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures={k:list(map(str,v)) for k,v in paths.items()},
        prompt=PROMPT, evaluator=signature(Path(__file__)), native=signature(Path(fixture.__code__.co_filename)),
        method="Use the same central-receipt trigger as the public test. Offer the usual input and native switch "
        "if the nearest other outfielder is at least two metres closer to the receiver. Freeze the rule before "
        "replaying the separate 60 archived fixtures of the incumbent. Compare matches by seed and report "
        "goals prevented and introduced, including cost on previously safe receipts."))
    with ProcessPoolExecutor(3) as pool:
        records=list(pool.map(fixture, [(p.parent,int(p.stem[6:]),dest) for p in paths["archived"]]))
    print("Replayed",len(records),"archived fixtures",flush=True)


def score():
    from evaluate_inkling import DecisionCache
    check(read(OUT/"design.json")["prompt"]==PROMPT,"Different switch prompt")
    reports={}
    for group,paths in sources().items():
        source=STUDY/"danger-receipts/challenger" if group=="public" else OUT/"archive-replays"
        cp=(paths[0].parent/"sampler-checkpoint.txt").read_text().strip()
        cache=DecisionCache(CACHE,"",cp)
        choices=[]
        totals={k:Counter() for k in ("usual","switch_if_closer","hosted")}
        try:
            for path in paths:
                result=read(source/path.name)
                seed=int(path.stem[6:])
                check(result["hashes"]["source"]==signature(path),"Different original match")
                events=result["events"]
                candidates=[r for r in events if r["marking"]["controlled_metres"]-r["marking"]["nearest_metres"]>=2]
                actions={}
                if candidates:
                    game=verified_game(path.parent,seed)
                    for event in candidates:
                        t=event["tick"]
                        r=game["decisions"][t]
                        key=r["reply"]
                        if key=="w":
                            continue
                        text=available_text(observation(r["state"],key,True),[key,"w"],SYSTEM)
                        pick=cache.choose(text,PROMPT)
                        check(pick in (key,"w"),"Unlisted action")
                        actions[t]=pick=="w"
                        choices.append(dict(seed=seed,tick=t,usual=key,chosen=pick,observation=text))
                for event in events:
                    t=event["tick"]
                    for name,change in (("usual",False),("switch_if_closer",t in actions),("hosted",actions.get(t,False))):
                        base,arm=(event["arms"][k] for k in ("usual","switch" if change else "usual"))
                        totals[name].update(receipts=1,changed=change,secure_regains=arm["regain"] is not None,
                            goals_for=arm["scored"],goals_against=arm["conceded"],
                            goals_prevented=base["conceded"] and not arm["conceded"],
                            goals_introduced=arm["conceded"] and not base["conceded"])
        finally:
            cache.db.close()
        save(OUT/(group+"-choices.json"),choices)
        reports[group]=dict(matches=len(paths),eligible=len(choices),totals=totals)
        save(OUT/"scorecard.json",reports)
        print(group,reports[group],flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["score"]:
        score()
    else:
        native()
