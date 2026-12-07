"""Write the Hard replay event scorecard from verified physical contacts and hosted picks."""
from pathlib import Path
import re
from statistics import median

from hard_evals import TRIALS, read
from hard_event_evals import FOLDERS, OUT, score
from hard_eval_report import table
from hard_replay_evals import pack
from match_store import save


EXTRA_READ = TRIALS / "defender-trailing-ball-v1" / "second-defensive-read"
LABELS = {
    "regained_goal_side_2s": "Got goal-side within 2 s",
    "established_shot_lane_block_2s": "Covered the direct shooting lane within 2 s",
    "closed_to_2m_within_1s": "Closed to 2 m within 1 s",
    "stable_regain_2s": "Team regained control within 2 s",
    "stable_regain_8s": "Team regained control within 8 s",
    "opponent_shot_before_regain": "Opponent shot before recovery",
    "opponent_shot_by_2s": "Opponent shot within 2 s, before recovery",
    "pass_released_2s": "Ball carrier actually kicked a pass within 2 s",
    "teammate_received_after_release": "A teammate received the pass",
    "receiver_held_three_ticks": "Receiver controlled three consecutive observations",
    "progressive_receipt": "Pass reached a teammate at least 5 m farther upfield",
    "matched_engine_pass_target": "Actual receiver matched the engine’s target",
    "receiver_moved_1m_or_released_05s": "Receiver moved 1 m or released the ball within 0.5 s",
    "own_offside_whistle": "Our team called offside",
    "own_half_turnover": "First loss of possession in our half",
    "own_shot_8s": "Our team kicked a shot during the opening play",
}


def fraction(counts):
    n = counts["opportunities"]
    return f'{counts["success"]}/{n}' if n else "—"


def pair(counts):
    return " → ".join(fraction(counts[k]) for k in ("usual", "chosen"))


def shot_time(ticks):
    return f"{ticks / 10:.1f} s" if ticks is not None else "no shot"


def receiver_prediction(observation, metrics):
    forecast = re.search(r"If the ground pass arrives at #(\d+) in about ([0-9.]+) s", observation)
    if not forecast:
        return None
    shirt = int(forecast[1])
    kicked = metrics["pass_type"] == "short pass"
    target = metrics["target"] if kicked else None
    receiver = metrics["receiver"] if kicked else None
    delay = metrics["receipt"] / 10 - float(forecast[2]) if receiver == shirt else None
    return dict(forecast_shirt=shirt, predicted_seconds=float(forecast[2]), short_kick=kicked,
                engine_target=target, actual_receiver=receiver,
                arrival_minus_forecast_seconds=round(delay, 2) if delay is not None else None)


def write_receiver_forecast(lines):
    folder = FOLDERS["finishing"]
    cases, _ = pack(folder)
    observations = read(folder / "receivers-next-shot.json")
    rows = {}
    for case in cases:
        if "p" in case["buttons"]:
            name = case["id"]
            events = read(OUT / "finishing" / f"{name}.json")["buttons"]["p"]["metrics"]
            rows[name] = receiver_prediction(observations[name], events)
    available = [r for r in rows.values() if r]
    delays = [r["arrival_minus_forecast_seconds"] for r in available if r["arrival_minus_forecast_seconds"] is not None]
    lines += ["", "## Did the passing context identify the right player?", "",
              f'We tried the short-pass button in all {len(rows)} finishing situations that offered it. '
              f'The prompt forecast a receiver in {len(available)}. The original carrier physically kicked '
              f'a short pass within two seconds in {sum(r["short_kick"] for r in available)} of those.', "",
              "| Forecast check | Correct | Eligible |", "| --- | ---: | ---: |"]
    for key, label in [("engine_target", "Named player matched the engine’s target at the kick"),
                       ("actual_receiver", "Named player actually received the ball")]:
        sample = [r for r in available if r[key] is not None]
        lines.append(f'| {label} | {sum(r["forecast_shirt"] == r[key] for r in sample)} | {len(sample)} |')
    if delays:
        lines += ["", f'When the forecast named the actual receiver ({len(delays)} passes), median arrival time '
                  f'minus forecast was {median(delays):+.2f} s. Median absolute error was '
                  f'{median(abs(t) for t in delays):.2f} s. Both times start at the decision.']
    save(OUT / "receiver-forecasts.json", rows)
    lines += ["", "In two positions the prompt named #7. The short pass reached #9 in one and #10 in the other. "
              "The #9 continuation scored. In the #10 situation, shooting directly scored. "
              "[First replay](finishing/finish-1707644494-710.json) · "
              "[Second replay](finishing/finish-465411965-1935.json) · "
              "[All receiver forecasts](receiver-forecasts.json)"]
    alternative = OUT / "alternate-receiver-forecast.json"
    if alternative.is_file():
        forecast = read(alternative)["results"]
        lines.extend(["", "The existing receiver model used match observations through the decision tick. Its "
                      "training, tuning and test fixtures were separate from these Hard finishing fixtures.", "",
                      "| What was forecast | Current prompt, one name | Model, first name | Model, either of two names |",
                      "| --- | ---: | ---: | ---: |"])
        for key, label in [("engine_target", "Engine target"), ("actual_receiver", "Actual receiver")]:
            r = forecast[key]
            lines.append("| " + label + " | " + " | ".join(f'{r[k]}/{r["eligible"]}' for k in
                         ("displayed", "frozen_model", "in_top_two")) + " |")
        lines += ["", "Naming two players gives the model two chances. Use this to measure coverage of plausible "
                  "outlets. The policy test below measures whether that information improved the choice of button. "
                  "[Receiver ranks for every pass](alternate-receiver-forecast.json)"]


def write_defense(lines, report):
    lines.extend(["", "## A second decision when our defender trails the ball", "",
                  "Inkling saw the same two buttons twice, in opposite orders. Agreement could change the button. "
                  "We sampled disjoint eight-second windows before the first concession. The table below includes "
                  "the decisions where Inkling changed its answer. Unchanged buttons have identical outcomes.", ""])
    phases = ("public", "separate")
    scores = [report[k]["changed"] for k in phases]
    rows = [["Event", *[f'{k.capitalize()} · {s["cases"]} changed' for k, s in zip(phases, scores)]],
            ["---", "---:", "---:"]]
    for key in scores[0]["metrics"]:
        rows.append([LABELS[key], *[pair(s["metrics"][key]) for s in scores]])
    lines.extend(table(rows))
    lines.extend(["", "### Which opponent shots changed?", ""])
    rows = [["Same position, different button", "Public", "Separate"], ["---", "---:", "---:"]]
    timing = [s["paired_timing"]["shot_before_regain"] for s in scores]
    for key, label in [("only_usual", "Shot only with original button"),
                       ("only_chosen", "Shot only with new button"),
                       ("both_events", "Shot with both buttons")]:
        rows.append([label, *[t[key] for t in timing]])
    rows.append(["Median change in shot time when both produced a shot",
                 *[f'{t["median_change_seconds"]:+.2f} s' if t["both_events"] else "—" for t in timing]])
    lines.extend(table(rows))
    lines.extend(["", "### All eligible positions", ""])
    totals = read(EXTRA_READ / "results.json")
    rows = [["Fixture set", "Positions", "Games with opportunities", "Stable regains", "Opponent reached the box", "Goals conceded"],
            ["---", "---:", "---:", "---:", "---:", "---:"]]
    for phase in phases:
        r = totals[phase]
        counts = r["totals"]
        rows.append([phase.capitalize(), r["positions"], r["seeds"],
                     *[f'{counts["usual"][k]} → {counts["second"][k]}' for k in
                       ("stable_regain_by_8s", "box_before_regain", "goals_against")]])
    lines.extend(table(rows))
    lines.extend(["", "On the public fixtures, the preceding prompt actually ran in the original match. On the separate "
                  "archived fixtures its schedule was reconstructed from recorded play. Several decisions can come "
                  "from one game. The counts describe these replay situations.", ""])
    examples = {}
    for phase in phases:
        for name, chosen in report[phase]["chosen_buttons"].items():
            rel = Path("event-replays") / phase / f"{name}.json"
            replay = read(EXTRA_READ / rel)
            usual = replay["usual"]
            a, b = (replay["buttons"][k]["metrics"]["shot_before_regain"] for k in (usual, chosen))
            if (a is None) == (b is None):
                continue
            label = "Shot removed" if b is None else "Shot introduced"
            examples.setdefault(label, f'- {label} at match tick {replay["tick"]}. Button `{usual}` gave '
                                f'{shot_time(a)} and `{chosen}` gave {shot_time(b)}. '
                                f'[Native events](../{EXTRA_READ.relative_to(TRIALS) / rel})')
    lines.extend(examples.values())


def main():
    lines = ["# What happens after Inkling chooses a button?", "",
             "Each replay starts from the same native match state for every button. The results follow the player’s "
             "decision for eight simulated seconds. Each continuation reproduces all 80 observations and recorded "
             "contacts twice. Goals cover the full eight seconds. The other events stop at the first restart or goal "
             "and include the shot or whistle that ended play.", "",
             "| Frozen set | Starting positions | Button continuations |", "| --- | ---: | ---: |"]
    for name in FOLDERS:
        paths = sorted((OUT / name).glob("*.json"))
        lines.append(f"| {name.capitalize()} | {len(paths)} | {sum(len(read(p)['buttons']) for p in paths)} |")
    lines += ["", "Fractions use the number of eligible opportunities for that button. A dash means there were none. "
              "Each arrow goes from the original match button to the hosted policy’s replay choice."]
    extra = EXTRA_READ / "event-scorecard.json"
    if extra.is_file() and set(read(extra)) == {"public", "separate"}:
        write_defense(lines, read(extra))
    write_receiver_forecast(lines)
    variants = [
        ("finishing", "finishing-receiver-shot-ranked", "Finishing with the receiver’s shooting angle in context"),
        ("ordinary", "replays-baseline", "Ordinary tactical decisions"),
        ("regressions", "regressions-baseline", "Decisions selected for sensitivity to the button"),
    ]
    two_receivers = "finishing-two-receivers-ranked"
    if (TRIALS / "reports" / f"{two_receivers}.json").is_file():
        variants.insert(1, ("finishing", two_receivers, "Finishing with two possible receivers in context"))
    for name, stem, title in variants:
        picks = read(TRIALS / "reports" / f"{stem}.json")
        result = score(FOLDERS[name], picks)
        save(OUT / f"{stem}.json", result)
        lines.extend(["", f"## {title}", ""])
        for task, card in result["tasks"].items():
            lines.extend([f'### {task.capitalize()} · {card["cases"]} decisions', "",
                          "| Event | Original button | Replay choice |", "| --- | ---: | ---: |"])
            for key, counts in card["metrics"].items():
                lines.append(f'| {LABELS[key]} | {fraction(counts["usual"])} | {fraction(counts["chosen"])} |')
            g = picks["tasks"][task]
            for key, label in [("goals_for", "Goals scored"), ("goals_against", "Goals conceded")]:
                lines.append(f'| {label} across these continuations | {g["usual"][key]} | {g["candidate"][key]} |')
            lines.append("")
        lines.append(f'[Per-task counts, paired event timing and changed replay IDs]({stem}.json)')
    lines += ["", "## Reading the events", "",
              "Goal-side measures whether the original defender gets nearer to our goal line than the original ball "
              "carrier. Shooting-lane coverage also requires being between the carrier and the middle of goal, "
              "within 2 m of that line and within 6 m of the carrier. Both stop when the opponent changes carrier, "
              "we regain possession, or the opponent shoots. Team recovery requires three consecutive observations "
              "of possession. A shot is a native kicked shot. Headers are recorded separately in the raw contacts.",
              "", "A pass requires a physical short, long or high kick by the original carrier within two seconds "
              "and before the first turnover. A completion requires a teammate to receive before an opponent does. "
              "Receiver movement is measured during possession. A quick pass or shot also counts as acting promptly. "
              "The first-loss location uses the ball position when an opponent first controls it.",
              "", "The regression set deliberately contains situations where an action changes the outcome. "
              "Its rates describe those situations. Fresh full Hard matches determine whether a candidate advances."]
    dest = OUT / "RESULTS.md"
    dest.write_text("\n".join(lines) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
