"""Outcome and tactical evaluations for full, single-player Hard football matches."""
from collections import Counter
from math import dist

import numpy as np

from crossing_play import crossing_stats
from match_analysis import score_totals
from own_half_possessions import own_half_outcomes
from passing_reward import passing_stats
from shot_preparation import metres


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def tactical_counts(game):
    rows = game["decisions"]
    states = [r["state"] for r in rows] + [game["final_state"]]
    counts = Counter()
    visits = own_half_outcomes(game)
    counts.update(own_half_visits=visits["visits"], controlled_exits=visits["controlled_exits"],
                  build_out_losses=visits["turnovers"])
    passes = passing_stats(game)
    counts.update(pass_requests=passes["attempts"], completions=passes["completed"],
                  progressive_completions=passes["progressive"], advancing_one_twos=passes["advancing_one_twos"])
    crosses = crossing_stats(game)
    counts.update(wide_loft_requests=crosses["attempts"], central_cross_receipts=crosses["central_receipts"],
                  central_cross_shots=crosses["central_shot_attempts"])

    # Trigger on the live ownership transition. Loose frames can bridge touches, even
    # while players change. Stop the chain across any restart or score change.
    last_owned = None
    next_window = Counter()
    in_attacking_box = False
    for t, s in enumerate(states):
        change = t and s["score"] != states[t-1]["score"]
        if s["mode"] != "normal" or change:
            last_owned = None
            in_attacking_box = False
        side, owner = s["possession"]
        if s["mode"] != "normal" or side < 0 or change:
            continue
        x = s["ball"][0]
        bx,by = metres(s["ball"])
        inside = side==0 and bx>=54.4-16.5 and abs(by)<=20.16
        if inside and not in_attacking_box and t>=next_window["box"]:
            if t+80 < len(states):
                counts["attacking_box_entries"] += 1
                next_window["box"] = t+80
                for after in states[t+1:t+81]:
                    if after["score"]!=s["score"]:
                        counts["box_entry_goals"] += after["score"][0]>s["score"][0]
                        break
                    if after["mode"]!="normal" or after["possession"][0]==1:
                        break
            else:
                counts["box_entries_censored"] += 1
        in_attacking_box = inside
        if last_owned is not None:
            prev, other, old_x = last_owned
            case = None
            if t-prev <= 40 and side == 1 and other == 0 and old_x < 0 and x < 0:
                case = "transition"
            elif t-prev <= 40 and side == 0 and other == 1 and owner == s["active"] and x < 0:
                marker = min((dist(metres(p), metres(s["ball"])) for p, on in
                              zip(s["theirs"], s["theirs_active"]) if on), default=float("inf"))
                if marker <= 4:
                    case = "regain"
            if case and t >= next_window[case]:
                horizon = 80 if case == "transition" else 30
                if t+horizon >= len(states):
                    counts[case+"_censored"] += 1
                else:
                    counts[case+"_cases"] += 1
                    next_window[case] = t+horizon
                    if case == "transition":
                        count_transition(counts, states[t+1:t+81], s)
                    else:
                        count_outlet(counts, states[t+1:t+31], s)
        last_owned = (t, side, x)
    return counts


def count_transition(counts, future, opening):
    own_streak = 0
    for s in future:
        if s["score"] != opening["score"]:
            counts["conceded_before_recovery"] += s["score"][1] > opening["score"][1]
            break
        if s["mode"] != "normal":
            break
        own_streak = own_streak+1 if s["possession"][0] == 0 else 0
        if own_streak == 3:
            counts["stable_recoveries"] += 1
            break


def count_outlet(counts, future, opening):
    receiver, streak = None, 0
    for s in future:
        if s["score"] != opening["score"] or s["mode"] != "normal":
            break
        side, shirt = s["possession"]
        if side == 1:
            counts["regain_lost_in_own_half"] += s["ball"][0] < 0
            break
        if side == 0 and shirt != opening["active"]:
            streak = streak+1 if receiver == shirt else 1
            receiver = shirt
            if streak == 3:
                counts["stable_outlets"] += 1
                break
        else:
            receiver, streak = None, 0


def tactics_summary(counts):
    definitions = {
        "build_out_loss_rate": ("build_out_losses", "own_half_visits"),
        "pressured_regain_outlet_3s": ("stable_outlets", "regain_cases"),
        "pressured_regain_lost_in_own_half_3s": ("regain_lost_in_own_half", "regain_cases"),
        "recovery_after_own_half_loss_8s": ("stable_recoveries", "transition_cases"),
        "conceded_before_recovery_8s": ("conceded_before_recovery", "transition_cases"),
        "progressive_passes_per_request": ("progressive_completions", "pass_requests"),
        "completed_passes_per_request": ("completions", "pass_requests"),
        "central_shots_per_wide_loft": ("central_cross_shots", "wide_loft_requests"),
        "goal_after_box_entry_8s": ("box_entry_goals","attacking_box_entries"),
    }
    return {name: dict(successes=counts[a], opportunities=counts[b], rate=fraction(counts[a], counts[b]))
            for name, (a,b) in definitions.items()}


def outcome_vector(score):
    a,b = score
    return [int(a>b and b==0), int(a>b), a, b, a-b]


def paired_intervals(pairs):
    names = ("clean_win_rate", "win_rate", "goals_for_per_match", "goals_against_per_match", "goal_difference_per_match")
    changes = np.array([np.subtract(outcome_vector(p["challenger"]), outcome_vector(p["current"])) for p in pairs])
    # Resample whole matched seeds so both policies always face the same draw.
    rng = np.random.default_rng(90731)
    samples = changes[rng.integers(len(changes), size=(5000,len(changes)))].mean(axis=1)
    return {name: dict(delta=float(delta), bootstrap_95=[float(lo),float(hi)])
            for name,delta,(lo,hi) in zip(names,changes.mean(axis=0),np.quantile(samples,[.025,.975],axis=0).T)}


def comparison(pairs):
    if not pairs or len({p["seed"] for p in pairs}) != len(pairs):
        raise ValueError("The paired evaluation needs distinct match seeds")
    totals = {arm:score_totals([p[arm] for p in pairs]) for arm in ("current","challenger")}
    a,b = totals["current"],totals["challenger"]
    changed = sum(p["first_changed_frame"] is not None for p in pairs)
    checks = {
        "different_actions": changed>0,
        "preserve_wins": b["wins"]>=a["wins"],
        "preserve_clean_wins": b["clean_wins"]>=a["clean_wins"],
        "protect_goals_against": b["goals_against"]<=a["goals_against"],
        "protect_goal_difference": b["goals_for"]-b["goals_against"] >= a["goals_for"]-a["goals_against"],
        "improve_clean_wins_or_concessions": b["clean_wins"]>a["clean_wins"] or b["goals_against"]<a["goals_against"],
    }
    return dict(matches=len(pairs), changed_matches=changed, totals=totals, checks=checks,
                passed=all(checks.values()), paired_deltas=paired_intervals(pairs))


def reliability(blocks):
    if len(blocks)!=2 or any(len(block)!=20 for block in blocks):
        raise ValueError("Reliability requires two complete blocks of twenty matches")
    seeds = [r["seed"] for block in blocks for r in block]
    if len(set(seeds))!=40:
        raise ValueError("Reliability fixtures overlap")
    totals = [score_totals([r["score"] for r in block]) for block in blocks]
    return dict(blocks=totals, passed=all(v["clean_wins"]==20 for v in totals))
