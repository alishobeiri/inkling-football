"""Ablate the outcome counts in a two-move prompt on the same held-out Hard positions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

from box_entry_footwork_context import SYSTEM
from compare_clean_defenses import frozen_json
from compare_defender_moves_in_similar_games import OUT as SOURCE, compare, entries, grade, split_bank
from evaluate_inkling import DecisionCache
from hard_evals import CACHE, check, read, signature
from match_store import save
from phase_controls import prompt_keys
from replay_box_entry_choices import fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from sampling_protocol import displayed_keys
from train_box_entry_footwork import BASE, wait_for


OUT = SOURCE / "two-move-prompt"


def messages(row, offer):
    """Keep the geometry and the two possible inputs constant for this ablation."""
    original = row["usual"]
    geometry, choices = row["text"].split(f"Previous policy chose {original}. ")
    descriptions = dict(s.split("=",1) for s in choices.split(" | "))
    keys = sorted((original, offer["key"]))
    labels = " | ".join(f"{k}={descriptions[k]}" for k in keys)
    ev = offer["independent"]
    evidence = {original:ev["original"], offer["key"]:ev["alternative"]}
    outcomes = ". ".join(f'{k} conceded {evidence[k]["ga"]} and regained the ball {evidence[k]["regains"]} times'
                         for k in keys)
    note = (f'Both buttons were replayed from the same {ev["n"]} similar positions in other Hard games. '
            f'With the following inputs held fixed for five seconds, {outcomes}. ')
    return geometry+labels, geometry+note+labels


def main():
    groups = fixtures()
    OUT.mkdir(exist_ok=True)
    setting = SOURCE/"initial/tuning.json"
    while not setting.exists():
        sleep(3)
    tuned = read(setting)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),retrieval=signature(SOURCE/"design.json"),
        selection=signature(setting),model=signature(BASE/"sampler-checkpoint.txt"),
        method="Follow up the mixed tuning result with a controlled test of the prompt itself. Use exactly the "
        "initial 80 training games, its tuning-selected margin, mirrored geometry, candidate pair and fixed action "
        "order. Remove the incumbent label from both menus. One menu gives locations and the two actions. The "
        "other adds each button's five-second concession and recovery count in the same independent neighbor games. "
        "Inkling chooses in both. With no suggested comparison, retain the original action. Evaluate both public "
        "and separate groups. Before full matches require the counts menu to concede fewer goals than the "
        "incumbent in both groups, preserve goals scored and penalties, and concede no more than the control "
        "in either group. Report all recoveries and require at least one goal saved versus the no-counts menu."))
    banks = split_bank(entries(groups["train"],NATIVE/"train"))
    seeds = {r["seed"] for bank in banks for r in bank}
    cache = DecisionCache(CACHE,SYSTEM,(BASE/"sampler-checkpoint.txt").read_text().strip())
    both_pass = True
    saved_vs_control = 0
    try:
        for name in ("public","archived"):
            wait_for(name,groups[name])
            rows = entries(groups[name],NATIVE/name)
            check(seeds.isdisjoint(r["seed"] for r in rows),"Evaluation seed in training bank")
            def choose(r):
                o = compare(r,banks,False)
                if o is None or o["strength"] <= tuned["margin"]:
                    return dict(seed=r["seed"],tick=r["tick"],usual=r["usual"],plain=r["usual"],counts=r["usual"])
                plain,counts = messages(r,o)
                check(set(displayed_keys(plain,prompt_keys(SYSTEM))) ==
                      set(displayed_keys(counts,prompt_keys(SYSTEM))) == {r["usual"],o["key"]},
                      "Count ablation changed the native menu")
                return dict(seed=r["seed"],tick=r["tick"],usual=r["usual"],offer=o,
                            plain=cache.choose(plain),counts=cache.choose(counts))
            with ThreadPoolExecutor(3) as pool:
                choices = list(pool.map(choose,rows))
            scores = {k:grade(rows,[p[k] for p in choices]) for k in ("usual","plain","counts")}
            a,b,c = (scores[k] for k in ("usual","plain","counts"))
            passed = (c["ga"] < a["ga"] and c["ga"] <= b["ga"] and c["gf"] >= max(a["gf"],b["gf"]) and
                      c["penalties"] <= min(a["penalties"],b["penalties"]))
            both_pass &= passed
            saved_vs_control += b["ga"]-c["ga"]
            summary = dict(positions=len(rows),offers=sum("offer" in p for p in choices),
                changed_by_counts=sum(p["plain"]!=p["counts"] for p in choices),results=scores,passed=passed)
            save(OUT/(name+"-choices.json"),choices)
            save(OUT/(name+"-result.json"),summary)
            print(name,summary,flush=True)
    finally:
        cache.db.close()
    save(OUT/"decision.json",dict(advance=both_pass and saved_vs_control>0,goals_saved_vs_plain=saved_vs_control))


if __name__ == "__main__":
    main()
