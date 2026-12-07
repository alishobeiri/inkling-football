"""Test whether covering an incoming carrier improves the frozen sprint policy itself."""
from itertools import chain
from time import sleep

from compare_challenge_followthrough import controls
from hard_eval_metrics import comparison
from hard_evals import check, read, verified_game
from match_store import save
from play_defensive_context_through_full_time import main as play, settings, study
from replay_box_entry_choices import fixtures


def compare(group, old, combined, change_log="added_box_cover"):
    while not (study(old)/"scorecard.json").exists():
        sleep(15)
    paths=fixtures()[group]
    seeds={int(path.stem[6:]) for path in paths}
    for policy in (old,combined):
        plan=read(study(policy)/"design.json")
        check(seeds==set(chain.from_iterable(plan["fixtures"])),"Different Hard opponents")
    records=[]
    for path in paths:
        seed=int(path.stem[6:])
        a,b=(read(study(policy)/policy/f"seed-{seed}.json")["records"][0] for policy in (old,combined))
        g=verified_game(path.parent,seed)
        check(a["source_sha256"]==b["source_sha256"] and a["current"]==b["current"]==g["score"],
              "Sprint policies do not share the same original match")
        base="".join(row["reply"] for row in g["decisions"])
        old_tape,new_tape=(controls(r,base) for r in (a,b))
        first=next((t for t,(left,right) in enumerate(zip(old_tape,new_tape,strict=True)) if left!=right),None)
        if first is None:
            check(a["challenger"]==b["challenger"] and a.get("end")==b.get("end"),"Identical controls diverged")
        else:
            check(any(e["tick"]==first and e["original"]==old_tape[first] and e["key"]==new_tape[first]
                      for e in b[change_log]),"First different input is missing from the new prompt's decision log")
        records.append(dict(seed=seed,current=a["challenger"],challenger=b["challenger"],first_changed_frame=first))
    result=comparison(records)
    save(study(combined)/"against-sprint-player.json",dict(**result,pairs=records))
    print(group,"against the sprint player",result["totals"],result["passed"],flush=True)
    return result["passed"]


def main():
    for name in ("shadow-box-entry","reassess-duel-speed"):
        check(read(study(name)/"scorecard.json")["passed"],"Parent failed public matches")
        check(read(study(name)/"design.json")["coaching"]==settings(name),"Parent has changed")
    for group,suffix in (("public",""),("archived","-archive")):
        joined="cover-and-reassess"+suffix
        play(joined)
        better=compare(group,"reassess-duel-speed"+suffix,joined)
        if not better or not read(study(joined)/"scorecard.json")["passed"]:
            break


if __name__=="__main__":
    main()
