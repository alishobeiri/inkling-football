"""Show Inkling measured returns for two attacking actions in similar, separate Hard matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from estimate_finishing_actions import OUT as BANK, inputs, kind
from hard_evals import DEVELOPMENT, check, read, signature, verified_game
from hard_finishing_evals import PACK, SYSTEM, situation
from hard_replay_evals import available_text, pack
from match_store import save
from qualify_unranked_defender_options import OUT as PUBLIC
from sampling_protocol import BALANCED_SUFFIX, MENU_SUFFIX
from test_counterattack_outlet_context import cached_player


OUT = BANK/"matched-attacks"
PROMPT = SYSTEM.removesuffix(MENU_SUFFIX) + (" The counts are from other matches whose attacking positions, "
    "aim and pressure were similar. Each button was tried from the same starting positions. Read the current "
    "angle and passing lane before choosing." + BALANCED_SUFFIX)
K = 8


def candidate(bank, xs, original):
    offers = []
    for other in xs:
        if kind(other) == kind(original):
            continue
        pair = xs[original] + xs[other][5:]
        by_seed = {}
        for r in bank:
            for a, left in r["options"].items():
                if kind(a) != kind(original):
                    continue
                for b, right in r["options"].items():
                    if kind(b) != kind(other):
                        continue
                    gap = dist(pair,left["x"]+right["x"][5:])
                    old = by_seed.get(r["seed"])
                    if old is None or gap < old[0]:
                        by_seed[r["seed"]] = (gap,left["outcomes"],right["outcomes"])
        if len(by_seed)<K:
            continue
        near = sorted(by_seed.values(),key=lambda v:v[0])[:K]
        totals = [Counter() for _ in range(2)]
        for _,left,right in near:
            totals[0].update(left)
            totals[1].update(right)
        a,b = totals
        net = b["goals_for"] - a["goals_for"]
        if net >= 2 and b["goals_against"] <= a["goals_against"]:
            offers.append((net, a["opponents_gained_in_open_play"]-b["opponents_gained_in_open_play"], other, totals))
    if offers:
        _,_,key,counts = max(offers,key=lambda v:v[:3])
        return key, counts


def wording(original, alternate, counts, text):
    def stats(button, v):
        return (f'{kind(button)}: {v["goals_for"]} goals for, {v["goals_against"]} against, '
                f'{v["teammate_received_before_loss"]} teammate receptions before losing the ball')
    evidence = (f'In eight similar matches, eight seconds after each play: '
                + stats(original,counts[0]) + '. ' + stats(alternate,counts[1]) + '. ')
    return evidence + available_text(text,[original,alternate],SYSTEM)


def main():
    bank = read(BANK/"fit-examples.json")
    validation = read(BANK/"validation-examples.json")
    public, answers = pack(PACK)
    fixtures = read(BANK/"fixtures.json")["groups"]
    paths = {s:Path(g["path"]) for g in fixtures["validation"] for s in g["seeds"]}
    public_paths = {s:PUBLIC/f"screen-{i}/current" for i,group in enumerate(DEVELOPMENT,1) for s in group}
    ids = [{r["seed"] for r in cohort} for cohort in (bank, validation, public)]
    check(sum(map(len,ids))==len(set.union(*ids)), "Overlapping finishing matches")
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(bank=signature(BANK/"fit-examples.json"),public=signature(PACK/"manifest.json"),
        archive=signature(BANK/"validation-examples.json"),implementation=signature(Path(__file__)),neighbors=K,
        method="Match the two types of button, goal angle, keeper, pressure, alignment and outlet features. "
               "Use the nearest measured pair from each of eight distinct training matches. Offer an alternate "
               "when it scored at least two extra goals across those pairs with no additional goals against. "
               "Inkling chooses the button. Require increased goals scored and no extra conceded in each test group."))
    report = {}
    for name, source in (("public",public),("archived",validation)):
        rows_by_seed = {}
        for r in source:
            rows_by_seed.setdefault(r["seed"],[]).append(r)
        lookup = public_paths if name=="public" else paths
        cache = cached_player(next(iter(lookup.values())))
        def evaluate(item):
            seed, rows = item
            game = verified_game(lookup[seed],seed)
            results = []
            for r in rows:
                t = r["tick"]
                native = game["decisions"][t]
                usual = native["reply"]
                label = (answers[r["id"]]["outcomes"] if name=="public" else
                         {k:v["outcomes"] for k,v in r["options"].items()})
                check(usual==(answers[r["id"]]["usual"] if name=="public" else r["usual"]), "Different original input")
                menu = situation(game,t)
                check(menu is not None and set(menu["options"])==set(label), "Different native attack menu")
                xs = {k:inputs(native["state"],k) for k in label}
                option = candidate(bank,xs,usual)
                other = chosen = usual
                if option:
                    other, counts = option
                    chosen = cache.choose(wording(usual,other,counts,menu["observation"]),PROMPT)
                    check(chosen in (usual,other), "Unlisted finishing input")
                results.append(dict(seed=seed,tick=t,original_button=usual,proposal=other,chosen=chosen,
                                    original=label[usual],forecast=label[other],inkling=label[chosen]))
            return results
        try:
            with ThreadPoolExecutor(3) as pool:
                rows = [r for batch in pool.map(evaluate,rows_by_seed.items()) for r in batch]
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        totals = {}
        for key in ("original","forecast","inkling"):
            totals[key]=sum((Counter(r[key]) for r in rows),Counter())
        a,b=totals["original"],totals["inkling"]
        changed=sum(r["chosen"]!=r["original_button"] for r in rows)
        stats=dict(cases=len(rows),offered=sum(r["proposal"]!=r["original_button"] for r in rows),changed=changed,
                   totals=totals,passed=changed>=3 and b["goals_for"]>a["goals_for"] and b["goals_against"]<=a["goals_against"])
        save(OUT/(name+"-choices.json"),rows)
        report[name]=stats
        print(name,stats,flush=True)
    save(OUT/"results.json",dict(groups=report,advance=all(r["passed"] for r in report.values())))


if __name__=="__main__":
    main()
