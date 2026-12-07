"""Show whether goal-based tuning ranks native football actions better on held-out matches."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from random import Random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def pairs(row):
    margins = {k:a-b for k, (a,b) in row["final_scores"].items()}
    for a,b in combinations(sorted(margins), 2):
        if margins[a] != margins[b]:
            yield (a,b), margins[a] > margins[b]


def state_test(data):
    # Fit a control that can learn every button-pair preference but sees no pitch.
    prior = defaultdict(Counter)
    for row in data["initial"]["training"]["rankings"]:
        for pair, outcome in pairs(row):
            prior[pair][outcome] += 1
    results = {}
    paired = defaultdict(lambda: [0, 0, 0])
    for stage in ("initial", "final"):
        directional = defaultdict(lambda: defaultdict(list))
        correct = total = 0
        for row in data[stage]["validation"]["rankings"]:
            ranks = row["token_logprobs"]
            for pair, outcome in pairs(row):
                a,b = pair
                diff = ranks[a] - ranks[b]
                hit = .5 if diff==0 else float((diff>0)==outcome)
                directional[pair][outcome].append(hit)
                totals = paired[row["seed"]]
                totals[0 if stage=="initial" else 1] += hit
                totals[2] += stage == "initial"
                votes = prior[pair]
                correct += .5 if votes[True]==votes[False] else float((votes[True]>votes[False])==outcome)
                total += 1
        reversal = [sum(sum(group)/len(group) for group in outcomes.values()) / 2
                    for outcomes in directional.values() if len(outcomes)==2]
        results[stage] = dict(state_blind_pair_accuracy=correct/total, reversible_button_pairs=len(reversal),
                              direction_balanced_accuracy=sum(reversal)/len(reversal) if reversal else None)
    rng = Random(7432)
    games = list(paired.values())
    deltas = []
    for _ in range(4000):
        sample = rng.choices(games, k=len(games))
        deltas.append(sum(after-before for before,after,_ in sample)/sum(n for _,_,n in sample))
    deltas.sort()
    results["paired_change"] = dict(games=len(games), accuracy_delta=sum(a-b for b,a,_ in games)/sum(n for _,_,n in games),
                                    game_bootstrap_interval_95=[deltas[99], deltas[3899]])
    return results


def draw(report, output):
    data = json.loads(report.read_text())
    validation = data["final"]["validation"]
    sensitivity = state_test(data)
    output.with_suffix(".json").write_text(json.dumps(sensitivity, indent=2) + "\n")
    seeds = {r["seed"] for r in validation["rankings"]}
    fig, (accuracy, regret) = plt.subplots(1, 2, figsize=(9.4, 4.6), constrained_layout=False)
    fig.subplots_adjust(left=.09, right=.955, top=.71, bottom=.24, wspace=.30)
    fig.suptitle("Can Inkling rank the better football action?", x=.06, y=.96,
                 fontsize=19, weight="bold", ha="left", color="#17313d")
    fig.text(.06, .80, f"Held out  ·  {len(seeds)} medium games  ·  {validation['positions']} positions"
             f"  ·  {validation['pairs']:,} action pairs with different outcomes", color="#49616d", fontsize=10)
    colors = ("#a7bac4", "#287c75")
    for ax, metric, title in ((accuracy, "pair_accuracy", "Picked the better button in a pair"),
                              (regret, "mean_goal_regret", "Goal margin left on the table")):
        values = [data[stage]["validation"][metric] for stage in ("initial", "final")]
        ax.bar([0, 1], values, width=.54, color=colors, zorder=2)
        ax.set_xticks([0, 1], ["Before tuning", "After tuning"])
        ax.set_xlim(-.55, 1.55)
        ax.grid(axis="y", color="#e1e8ea", linewidth=.7)
        ax.tick_params(length=0, labelcolor="#3e555f")
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", fontsize=11, color="#17313d", weight="bold")
        if metric == "pair_accuracy":
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            baseline = sensitivity["initial"]["state_blind_pair_accuracy"]
            ax.axhline(baseline, color="#566d79", lw=1, ls=":", zorder=3)
        else:
            ax.set_ylim(0, max(1, max(values)*1.24))
        for i, value in enumerate(values):
            label = f"{value:.1%}" if metric == "pair_accuracy" else f"{value:.2f}"
            ax.text(i, value+.035*ax.get_ylim()[1], label, ha="center", color="#17313d", fontsize=11,
                    weight="bold", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    fig.text(.06, .084, f"Dotted line ({baseline:.1%}) ranks each button pair using training results alone. Inkling also sees the field.",
             color="#49616d", fontsize=9)
    fig.text(.06, .035, "Goal margin left on the table is the best replayed final goal difference minus the model’s choice. Lower is better.",
             color="#49616d", fontsize=9)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.report, args.output)
