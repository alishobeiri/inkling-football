"""Locate the live sprint prompt on the original timeline of every Hard development match."""
from collections import Counter
from pathlib import Path

from brake_before_the_shot import COOLDOWN, offer
from hard_evals import check, read, signature, verified_game
from match_store import save
from replay_defense_before_the_scoring_kick import OFFSETS, OUT as SHOTS, SOURCE, STUDY
from review_speed_after_a_handover import next_offer


def main():
    plans = read(STUDY/"design.json")["screen"]
    shot_design = read(SHOTS/"design.json")
    check(shot_design["source"] == signature(SOURCE), "Different shot review")
    shots = set(shot_design["fixtures"])
    totals = Counter()
    handovers = Counter()
    timed = {str(offset):Counter() for offset in OFFSETS}
    cases = []
    for block_no, block in enumerate(plans, 1):
        folder = STUDY/f"screen-{block_no}/challenger"
        for seed in block:
            game = verified_game(folder,seed)
            rows = game["decisions"]
            states = [r["state"] for r in rows] + [game["final_state"]]
            first_goal = next((t for t,s in enumerate(states) if s["score"][1]), None)
            raw, shown, revised = set(), [], []
            live = dict(decisions=rows)
            for t,r in enumerate(rows[:first_goal]):
                if next_offer(live, t, r["reply"]) is not None:
                    revised.append(t)
                if offer(r["state"],r["reply"]) is not None:
                    raw.add(t)
                    if not shown or t - shown[-1] >= COOLDOWN:
                        shown.append(t)
            complete = [t for t in shown if t+50 < len(states)]
            soon = sum(first_goal is not None and t < first_goal <= t+50 for t in complete)
            revised_complete = [t for t in revised if t+50 < len(states)]
            handovers.update(alerts=len(revised), complete_five_seconds=len(revised_complete),
                             alerts_followed_by_first_concession_5s=sum(first_goal is not None and t < first_goal <= t+50
                                                                      for t in revised_complete))
            totals.update(matches=1, alerts=len(shown), complete_five_seconds=len(complete),
                          alerts_followed_by_first_concession_5s=soon, matches_with_alert=int(bool(shown)))
            case = dict(seed=seed, alerts=shown, handover_alerts=revised, first_concession=first_goal)
            if seed in shots:
                replay = read(SHOTS/f"match-{seed}.json")
                check(replay["stamp"]["trace"] == signature(folder/f"match-{seed}.json")
                      and replay["goal"] == first_goal, "Mismatched shot replay")
                shot = replay["timings"]["0"]
                near = [t for t in shown if 0 <= shot-t <= 12]
                handovers.update(with_alert_in_last_12_ticks=int(any(0 <= shot-t <= 12 for t in revised)))
                totals.update(opposing_shots=1, with_alert_in_last_12_ticks=int(bool(near)))
                case.update(shot=shot, alerts_within_12_ticks_before_shot=near)
                for offset in OFFSETS:
                    k = str(offset)
                    if k not in replay["timings"]:
                        continue
                    t = replay["timings"][k]
                    saved = replay["forks"][str(t)]["arms"]["R"]["conceded"] is None
                    timed[k].update(cases=1, release_saved=int(saved), saved_and_live_eligible=int(saved and t in raw),
                                    saved_and_prompt_shown=int(saved and t in shown),
                                    saved_and_handover_prompt_shown=int(saved and t in revised))
            cases.append(case)
    check(len(cases)==len({r["seed"] for r in cases})==sum(map(len,plans)) and totals["opposing_shots"]==len(shots),
          "Incomplete timing test")
    out = STUDY/"braking-on-the-actual-approach"/"alert-timing.json"
    out.parent.mkdir(exist_ok=True)
    save(out, dict(coach=signature(Path(offer.__code__.co_filename)), review=signature(SOURCE),
                   totals=totals, handover_coach=signature(Path(next_offer.__code__.co_filename)),
                   handovers=handovers, by_offset=timed, cases=cases))
    print(dict(totals), dict(handovers), {k:dict(v) for k,v in timed.items()}, flush=True)


if __name__ == "__main__":
    main()
