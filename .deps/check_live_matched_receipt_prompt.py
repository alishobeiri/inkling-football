"""Score the live-match wording at exactly the same native receptions as the historical-evidence drill."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from coach_receipt_from_similar_matches import reconsider, settings
from hard_danger_receipt_evals import WINDOW
from hard_evals import check, read, verified_game
from learn_when_to_keep_defensive_run import summary
from match_store import save
from show_paired_outcomes_for_receivers import BUTTONS, OUT
from test_counterattack_outlet_context import cached_player
from test_switch_when_teammate_is_closer import OUT as PRIOR, sources


def main():
    cfg = settings()
    output = {}
    for group, paths in sources().items():
        source = OUT.parents[1]/"challenger" if group == "public" else PRIOR/"archive-replays"
        drill = {(r["seed"],r["tick"]):r for r in read(OUT/(group+"-choices.json"))}
        cache = cached_player(paths[0].parent)
        def score(path):
            seed = int(path.stem[6:])
            g = verified_game(path.parent,seed)
            events = {r["tick"]:r for r in read(source/path.name)["events"]}
            rows = []
            for t,row in enumerate(g["decisions"][:len(g["decisions"])-WINDOW+1]):
                if row["state"]["score"][1]:
                    break
                selected = reconsider(g,t,row["reply"],lambda m:cache.choose(m[1]["content"],m[0]["content"]),cfg)
                # Each exam item starts from the original trajectory with no previous intervention.
                g.pop("receipt_press",None)
                if t in events:
                    choice = next((arm for arm,k in BUTTONS.items() if k==selected and k!=row["reply"]), "usual")
                    rows.append(dict(seed=seed,tick=t,arms=events[t]["arms"],choice=choice,drill=drill[seed,t]["choice"]))
                else:
                    check(selected == row["reply"], "Live policy changed an unlabelled defensive position")
            check({(r["tick"],r["offered"]) for r in g.get("receipt_log",[])} ==
                  {(t,BUTTONS[v["proposal"]]) for (s,t),v in drill.items() if s==seed and v["proposal"]},
                  "Live and replay policies offered different choices")
            return rows
        try:
            with ThreadPoolExecutor(2) as pool:
                rows = [r for batch in pool.map(score,paths) for r in batch]
        finally:
            cache.db.close()
            for specialist in cache.specialists.values():
                specialist.db.close()
        check(len(rows)==len(drill), "Missing receptions")
        r = summary(rows,[v["choice"] for v in rows])
        r["actions"] = Counter(v["choice"] for v in rows)
        r["different_from_drill"] = sum(v["choice"] != v["drill"] for v in rows)
        output[group] = r
        print(group,r,flush=True)
    save(OUT/"live-prompt.json",output)


if __name__ == "__main__":
    main()
