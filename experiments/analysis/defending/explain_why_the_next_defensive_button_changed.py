"""Exchange only the four preceding buttons at the first visible split in paired games."""
from hard_evals import check, read, verified_game
from match_store import save
from player_context import messages_at
from trace_held_controls_in_the_box import OUT, TRIAL


def swap(game, partner, tick):
    rows = game["decisions"]
    prior = rows[:tick].copy()
    for i in range(max(0, tick-4), tick):
        other = partner["decisions"][i]
        check(rows[i]["state"] == other["state"], "Earlier visible states differ")
        prior[i] = dict(rows[i], action=other["action"], reply=other["reply"])
    return messages_at(dict(game, decisions=[*prior, rows[tick]]), tick)


def main():
    result = []
    for case in read(OUT/"result.json")["cases"]:
        delay = case.get("live_pitch_difference_after_ticks")
        if not case.get("both_continue") or delay is None:
            continue
        seed = case["seed"]
        folder = next(TRIAL.glob(f"confirmation-batch-*/current/match-{seed}.json")).parent
        a, b = [verified_game(p, seed) for p in (folder, folder.parent/"challenger")]
        tick = case["tick"] + delay - 1
        x, y = [g["decisions"][tick] for g in (a,b)]
        check(x["state"] == y["state"], "Pitch already changed")
        pa, pb = [messages_at(g,tick) for g in (a,b)]
        exchanged = swap(a,b,tick) == pb and swap(b,a,tick) == pa
        result.append(dict(seed=seed, first_button=case["tick"], first_pitch_change=tick+1,
                           raw_buttons=[x["reply"], y["reply"]], last_four_sufficient=exchanged,
                           ordinary_menu_on_both=all("From past demonstrations" in p[1]["content"] for p in (pa,pb)),
                           original=pa[1]["content"], alternative=pb[1]["content"]))
    save(OUT/"four-button-history.json", result)
    print(len(result), "physical splits,", sum(r["last_four_sufficient"] for r in result), "explained by button history")


if __name__=="__main__":
    main()
