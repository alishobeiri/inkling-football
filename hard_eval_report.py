"""Refresh the readable scorecards for the Hard evaluation suite."""
from collections import Counter, defaultdict
from math import sqrt
from statistics import NormalDist, median
from hard_decision_opportunities import markdown as decision_markdown, results as decision_results
from hard_evals import TRIALS,read,signature
from hard_replay_evals import PACK, REGRESSIONS, FINISHING, REGAIN_PACKS, DANGER_PACK, grade, pack, rank_action_pairs
from hard_regain_replay_pack import turnover_counts


def table(rows):
    return ["| "+" | ".join(str(v) for v in row)+" |" for row in rows]


def recent_full_match_results():
    root = TRIALS / "defender-trailing-ball-v1"
    rows = [["Challenger", "Compared with", "Hard matches", "Wins", "Clean wins", "Scored", "Conceded", "Decision"],
            ["---", "---", "---", "---:", "---:", "---:", "---:", "---"]]
    for experiment, name, reference, card, cohorts in (
        ("reassess-duel-speed", "Sprint reassessment", "Incumbent", "scorecard.json", ("", "-archive", "-confirmation")),
        ("restart-while-scoreless", "Free-kick choice at 0–0", "Sprint", "against-sprint-player.json", ("", "-archive")),
        ("incumbent-scoreless-delivery", "Free-kick choice at 0–0", "Incumbent", "scorecard.json", ("", "-archive", "-confirmation")),
        ("cover-pass-behind-presser", "Cover the pass behind the teammate who presses", "Incumbent", "scorecard.json", ("", "-archive", "-confirmation")),
    ):
        for suffix in cohorts:
            path = root / ("full-matches-" + experiment + suffix) / card
            if not path.is_file():
                continue
            result = read(path)
            before, after = (result["totals"][key] for key in ("current", "challenger"))
            group = {"": "public", "-archive": "separate", "-confirmation": "fresh"}[suffix]
            rows.append([f"[{name}]({path.relative_to(TRIALS)})", reference, f'{result["matches"]} {group}',
                         *[f"{before[key]} → {after[key]}" for key in ("wins", "clean_wins", "goals_for", "goals_against")],
                         "Passed this group" if result["passed"] else "Failed this group"])
    direct=TRIALS/"compare-box-entry-movements-v1"
    stages=[]
    path=direct/"scorecard.json"
    if path.exists():
        stages=[(path,{"screen":"public","confirmation":"fresh"}[phase],z) for phase,z in read(path)["stages"].items()]
    path=direct/"separate-scorecard.json"
    if path.exists():
        stages.insert(1,(path,"separate",read(path)))
    for path,group,result in stages:
        a,b=(result["totals"][k] for k in ("current","challenger"))
        rows.append([f"[Compare two movements at box entry]({path.relative_to(TRIALS)})","Incumbent",
                     f'{result["matches"]} {group}',*[f"{a[k]} → {b[k]}" for k in ("wins","clean_wins","goals_for","goals_against")],
                     "Passed this group" if result["passed"] else "Failed this group"])
    if len(rows) == 2:
        return []
    return ["", "## Full Hard matches and fresh confirmation", "",
            "Both players start on identical seeds in each row. A clean win is a victory with zero goals conceded. "
            "The public and separate sets are development fixtures. Fresh confirmation uses previously reserved kickoffs.",
            "", *table(rows)]


def box_footwork_results():
    root=TRIALS/"defender-trailing-ball-v1"
    forecast=root/"full-matches-cover-pass-behind-presser/before-the-carrier-kicks/shot-or-pass"
    choices=root/"first-control-in-our-box/paired-choices"
    if not (forecast/"archived-result.json").exists():
        return []
    lines=["","## Reading the shot or pass at the edge of our box","",
           "The forecast estimates the next 1.2 seconds before a concession, using only observations available to the "
           "defender. A lower multiclass Brier score means the assigned probabilities agreed more closely with the "
           "physical shots, passes and other outcomes recorded by the engine.",""]
    rows=[["Hard fixtures","Box entries","Shots / passes / other","Brier by distance","Brier with movement and cover"],
          ["---","---:","---:","---:","---:"]]
    for group,n in (("public",40),("archived",60)):
        path=forecast/(group+"-result.json")
        a=read(path)["groups"]["box entry"]
        counts=a["observed"]
        rows.append([f"[{n} {group}]({path.relative_to(TRIALS)})",a["opportunities"],
                     " / ".join(str(counts.get(k,0)) for k in ("shot","pass","other")),
                     f'{a["distance"]["brier"]:.3f}',f'{a["forecast"]["brier"]:.3f}'])
    lines+=table(rows)
    for group,label in (("public","public"),("archived","separate")):
        path=choices/"forecast-in-the-box-menu"/(group+"-result.json")
        if path.exists():
            a=read(path)["effect_of_numbers"]
            lines+=["",f'In the {label} games, adding the probabilities to the same hosted menu changed {a["changed"]} '
                    f'of {a["cases"]} choices. Concessions within five seconds went from {a["before"]} to {a["after"]} '
                    f'and secure regains from {a["regains_before"]} to {a["regains_after"]}. '
                    f'[Paired replays]({path.relative_to(TRIALS)})']
    returns=choices/"defensive-footwork/inkling-returns"
    if (returns/"training-counts.json").exists():
        sample=read(returns/"training-counts.json")
        lines+=["","### Learning the defensive action ranking","",
                f'{sample["informative"]} of {sample["all_entries"]} box entries in the 80 training games had '
                "at least two native inputs with different five-second returns. The reward credits a goal scored "
                "and a secure regain and penalizes a goal conceded or an opposing penalty. "
                f'[Training design]({(returns/"design.json").relative_to(TRIALS)})']
        rows=[["Hard fixtures","Player","Entries","Changed inputs","Conceded","Scored","Secure regains","Penalties against"],
              ["---","---","---:","---:","---:","---:","---:","---:"]]
        for group,n in (("public",40),("archived",60)):
            path=returns/(group+"-result.json")
            if path.exists():
                arms=read(path)["results"]
                for k,title in (("incumbent","Incumbent"),("plain","Same menu, initial weights"),("trained","Inkling trained on returns")):
                    a=arms[k]
                    rows.append([f'[{n} {group}]({path.relative_to(TRIALS)})',title,
                                 *[a[x] for x in ("cases","changed","ga","gf","regains","penalties")]])
            pair=returns.parent/"inkling-action-pairs"/(group+"-result.json")
            if pair.exists():
                a=read(pair)["pairs"]
                rows.append([f'[{n} {group}]({pair.relative_to(TRIALS)})',"Inkling trained to rank pairs",
                             *[a[x] for x in ("cases","changed","ga","gf","regains","penalties")]])
        if len(rows)>2:
            lines+=["",*table(rows)]
    counts=returns.parent/"moves-in-similar-games/two-move-prompt"
    for group in ("public","archived"):
        path=counts/(group+"-result.json")
        if path.is_file():
            z=read(path)
            a,b=(z["results"][k] for k in ("plain","counts"))
            lines+=["",f'In the {group} fixtures, adding results from similar positions to the same two-move menu '
                    f'changed {z["changed_by_counts"]} of {z["offers"]} hosted choices. Five-second concessions '
                    f'went from {a["ga"]} to {b["ga"]} and secure regains from {a["regains"]} to {b["regains"]}. '
                    f'[Held-out comparison]({path.relative_to(TRIALS)})']
    direct=TRIALS/"compare-box-entry-movements-v1"
    for group in ("public","archived"):
        path=direct/"five-second-replays"/(group+"-result.json")
        if path.is_file():
            z=read(path)
            a,b,c=(z[k] for k in ("usual","suggested","inkling"))
            lines+=["",f'At {a["cases"]} box entries in the {group} games, always taking the second movement '
                    f'would have conceded {b["ga"]} times in five seconds. Inkling chose it {c["changed"]} times. '
                    f'Concessions went from {a["ga"]} to {c["ga"]} and recoveries from {a["regains"]} to {c["regains"]}. '
                    f'[Native replays for the full-match prompt]({path.relative_to(TRIALS)})']
    for group in ("tune","public","archived"):
        path=direct/"earlier-warning"/(group+"-result.json")
        if path.exists():
            z=read(path)
            a,b,c=(z["results"][k] for k in ("incumbent","usual_time","early"))
            lines+=["",f'Across {a["cases"]} nonoverlapping eight-second attacks in {z["matches"]} {group} games, '
                    f'concessions were {a["ga"]} for the incumbent, {b["ga"]} with the ordinary warning, and '
                    f'{c["ga"]} with the 1.4-second warning. Secure regains were {a["regains"]}, {b["regains"]} and '
                    f'{c["regains"]}. [Comparison from identical starting positions]({path.relative_to(TRIALS)})']
    return lines


def pass_and_press_scorecard():
    player=TRIALS/"defender-trailing-ball-v1/full-matches-reassess-duel-speed"
    restarts=player/"free-kick-receivers/ground-or-lob/reacting-receiver"
    pressure=player/"unopposed-carrier/reachable-press"
    rows=[["Decision","Hard fixtures","Situations","Measurement","Original → alternative"],
          ["---","---","---:","---","---:"]]
    for group,label in (("public","40 development matches"),("archived","60 separate matches")):
        for folder in (restarts,restarts/"aim-at-support",pressure):
            source=folder/(group+"-result.json")
            if not source.is_file():
                continue
            result=read(source)
            arms=result["arms"]
            if folder==restarts:
                title="Ground pass in place of a lob"
                a,b=arms["usual"],arms["reacting"]
                n=result["positions"]
                metrics=(("lost_before_secured","Turnover before secure control, 12 s"),
                         ("scored","Goals scored, 12 s"),("conceded","Goals conceded, 12 s"))
            elif folder==pressure:
                title="Press with a defender projected to reach the carrier"
                a,b=arms["usual"],arms["reachable_chosen"]
                n=a["events"]
                metrics=(("shots","Runs that led to a shot against, 6 s"),("conceded","Goals conceded, 6 s"))
            else:
                title="Hold direction toward the nearby outlet"
                a,b=arms["live"],arms["hold"]
                n=result["positions"]
                metrics=(("targeted_support","Kicks aimed at the named teammate"),)
            for key,description in metrics:
                rows.append([f'[{title}]({source.relative_to(TRIALS)})',label,n,description,f'{a[key]} → {b[key]}'])
    if len(rows)==2:
        return []
    return ["","## Decision-level results for passing and pressing","",
            "Each pair starts at the same position. Inkling plays the next 12 seconds in the ground-pass comparison. "
            "The aiming and pressing drills replay the other recorded inputs. Full-match wins and clean sheets "
            "determine whether a change advances.","",*table(rows)]


def clean_win_interval(blocks):
    wins=sum(b["clean_wins"] for b in blocks)
    n=sum(b["wins"]+b["draws"]+b["losses"] for b in blocks)
    rate=wins/n
    z=NormalDist().inv_cdf(.975)
    denom=1+z*z/n
    centre=(rate+z*z/(2*n))/denom
    half=z*sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denom
    return f"{wins}/{n} clean wins ({100*rate:.1f}%). The 95% Wilson interval across these fixtures is {100*(centre-half):.1f}% to {100*(centre+half):.1f}%."


def paired_table(reports):
    rows=[["Trial and stage","Pairs","Wins","Clean wins","Goals for","Goals against","Decision"],
          ["---","---:","---:","---:","---:","---:","---"]]
    for p,record in reports:
        for stage,s in record["stages"].items():
            a,b=(s["totals"][arm] for arm in ("current","challenger"))
            label=p.parent.name if p.parent.name!="reports" else p.stem
            failed=[k.replace("_"," ") for k,ok in s["checks"].items() if not ok]
            decision="Kept incumbent. Failed "+", ".join(failed) if failed else "Passed this group"
            if record["verdict"]=="quick feedback only":
                stage="quick"
                decision="Development feedback"
            name=f"[{label} · {stage}]({p.relative_to(TRIALS)})"
            rows.append([name,s["matches"],*[f"{a[k]} → {b[k]}" for k in ("wins","clean_wins","goals_for","goals_against")],
                         decision])
        if r:=record.get("reliability"):
            first,second=[b["clean_wins"] for b in r["blocks"]]
            rows.append([f"{label} · reliability","2 × 20","",f"{first}/20 and {second}/20","","",
                         "Reliability target met" if r["passed"] else "Reliability target missed"])
    return table(rows)


def goalward_kicks():
    parent = TRIALS / "defender-trailing-ball-v1"
    review = parent / "conceded-goal-review" / "first-concession-kicks.json"
    if not review.exists():
        return []
    data = read(review)
    ours = [r for r in data["records"] if r["last_kick"] and r["last_kick"]["team"] == 0]
    lines = ["", "## Kicks made while running toward our own goal", "",
             f'In {len(ours)} of the {data["first_concessions"]} first concessions by the trailing-defender '
             f'candidate on the public fixtures, our outfielder made the final kick. [Native contacts]({review.relative_to(TRIALS)})']
    deliveries = [r["pass_to_shooter"] for r in data["records"] if "pass_to_shooter" in r]
    if deliveries:
        delays = [(play["shot"] - play["received"])/10 for play in deliveries]
        quick = sum(delay <= 1 for delay in delays)
        lines += ["", f"On {len(deliveries)} first concessions, a completed opponent pass reached the eventual "
                  f"shooter within eight seconds of the shot. The median time from receiving to shooting was "
                  f"{median(delays):.1f} s. In {quick}/{len(delays)} cases it was at most one second."]
    rows = [["Hosted prompt", "Fixture set", "Eight-second replays", "Changed a button", "Goals conceded"],
            ["---", "---", "---:", "---:", "---:"]]
    for name, label in [("goalward-kick-replays", "Momentum, agreement in both orders"),
                        ("ranked-goalward-kick-replays", "Momentum, rank split answers"),
                        ("goalward-loft-risk-replays", "Momentum and keeper position, rank split answers")]:
        f = parent / name / "results.json"
        if f.is_file():
            for group, v in read(f).items():
                a, b = (v["totals"][arm]["goals_against"] for arm in ("usual", "candidate"))
                rows.append([f"[{label}]({f.relative_to(TRIALS)})", group, v["positions"], v["changed"], f"{a} → {b}"])
    if len(rows) > 2:
        lines += ["", *table(rows)]
    rows = [["Full public match study", "Matches", "Clean wins", "Wins", "Goals scored", "Goals conceded", "Development"],
            ["---", "---:", "---:", "---:", "---:", "---:", "---"]]
    for f,label in [(parent / "goalward-kick-full-development/scorecard.json", "Own-goal momentum and keeper"),
                    (parent / "goal-line-intersection-full-development/scorecard.json", "Own-goal cue only on a run between the posts"),
                    (parent / "full-matches-protect-lead/scorecard.json", "Defensive prompt while protecting a lead"),
                    (parent / "full-matches-incoming-receiver/scorecard.json", "Switch while the opponent pass travels"),
                    (parent / "full-matches-calibrated-receiver/scorecard.json", "Switch with calibrated completion chance"),
                    (parent / "full-matches-ground-outlet/scorecard.json", "Ground outlet after a recovery near goal"),
                    (TRIALS / "trailing-defender-second-read-v1/use-only-at-nil-nil/scorecard.json", "Extra defensive decision only at 0–0")]:
        if f.is_file():
            r = read(f)
            a, b = (r["totals"][k] for k in ("current", "challenger"))
            rows.append([f"[{label}]({f.relative_to(TRIALS)})", r["matches"],
                         *[f"{a[k]} → {b[k]}" for k in ("clean_wins","wins","goals_for","goals_against")],
                         "Passed" if r["passed"] else "Kept incumbent"])
    if len(rows) > 2:
        lines += ["", *table(rows)]
    outcomes = parent / "learned-goalward-exits/results.json"
    if outcomes.is_file() and "held" in (phases := read(outcomes)):
        rows = [["Forced turn when running between our posts", "Situations", "Turns", "Goals conceded"],
                ["---", "---:", "---:", "---:"]]
        for phase, label in (("train", "Rule selection, 100 matches"), ("held", "Held out, 60 matches")):
            a, b = (phases[phase][arm] for arm in ("original", "candidate"))
            rows.append([label, b["cases"], b["turns"], f'{a["goals_against"]} → {b["goals_against"]}'])
        lines += ["", *table(rows), "",
                  "This diagnostic forces the turn. In the full-match experiment Inkling chooses whether to turn. "
                  f"[Native outcomes]({outcomes.relative_to(TRIALS)})"]
    clip = TRIALS / "own-goal-running-line-v1/own-goal-comparison.mp4"
    if clip.is_file():
        lines += ["", f"[Watch #3 approach the same regain in both matches]({clip.relative_to(TRIALS)})."]
    lead_clip = TRIALS/"protect-clean-lead-v1/protecting-a-one-goal-lead.mp4"
    if lead_clip.is_file():
        lines += ["", f"[Watch the two defensive runs from the same 1–0 lead]({lead_clip.relative_to(TRIALS)})."]
    outlet = parent/"goalward-ground-outlet/results.json"
    if outlet.is_file():
        rows = [["Decision", "Fixtures", "Opportunities", "Low pass requested", "Teammate controls first within 3 s",
                 "Goals against"], ["---", "---", "---:", "---:", "---:", "---:"]]
        labels = {"usual":"Original kick", "turn":"Forced turn", "low_pass":"Forced ground pass", "hosted":"Inkling chooses"}
        for name, rec in read(outlet).items():
            for arm,g in rec["groups"].items():
                rows.append([labels[arm],name,rec["positions"],g["passes"],g["teammate_before_loss_3s"],g["goals_against"]])
        lines += ["", "### Ground outlet after a goalward regain", "", *table(rows), "",
                  f"The low pass is offered when the projected route to an onside outfielder has clearance. "
                  f"[Eight-second results]({outlet.relative_to(TRIALS)})"]
    return lines


def receiver_defense():
    source = TRIALS / "defender-trailing-ball-v1/receiver-defense/current/summary.json"
    if not source.is_file():
        return []
    s = read(source)
    rows = [["At the first controlled reception", "Receipts", "Direct shots", "Goals from those shots",
             "Shots within 1 s", "Median receipt to shot"], ["---", "---:", "---:", "---:", "---:", "---:"]]
    for group, r in s["groups"].items():
        med = r["median_seconds_to_shot"]
        label = "Nearest outfielder under game control" if group == "Another outfielder nearer" else group
        rows.append([label, r["receipts"], r["shots"], r["goals"], r["shots_within_one_second"],
                     "—" if med is None else f"{med:.2f} s"])
    lines = ["", "## Defending the receiver in our third", "",
            f'Across {s["matches"]} complete Hard incumbent matches, track each completed open-play opponent pass '
            "received in our third. Count a shot by that receiver in the same possession within eight seconds of "
            "the pass. The lane is covered when an outfielder stands between receiver and goal, within 2 m of "
            "that line and 6 m of the receiver. Rows split the same receptions in three ways.", "",
            *table(rows), "", f'{s["groups"]["All receivers"]["goals"]} of the {s["goals_against"]} goals conceded '
            "came from shots meeting this definition. The timing columns use only receptions followed by a shot. "
            f'[Counts and per-match files]({source.parent.relative_to(TRIALS)})']
    switches = source.parent / "switch-at-release/summary.json"
    if switches.is_file():
        trial = read(switches)
        rows = [["Before the switch", "Flights", "Nearest selected after original button",
                 "Nearest selected after switch", "Different shirt from original"], ["---", "---:", "---:", "---:", "---:"]]
        for label, group in trial["groups"].items():
            rows.append([label, group["cases"], group["usual_selected_nearest"], group["switch_selected_nearest"],
                         group["different_from_original"]])
        lines += ["", "### Who does the native switch select?", "",
                  "From the first observation after the kick, compare the original button and a single switch. "
                  "Include open flights where the ball is loose, an outfielder is controlled and the eventual "
                  "receiver has yet to receive. Nearest means the outfielder closest to that receiver before "
                  "either button. Read the controlled shirt one simulation tick later.", "", *table(rows), "",
                  f'The original player requested a switch in {trial["original_switches"]} of these cases. '
                  f'[One-tick native comparisons]({switches.relative_to(TRIALS)})']
    study = source.parents[2] / "switch-on-predicted-receiver"
    forecasts = study / "forecast-results.json"
    if forecasts.exists():
        rows = [["Fixtures", "Switch opportunities", "Correct receiver", "Correct with ≥0.5 s to act"],
                ["---","---:","---:","---:"]]
        for name, record in read(forecasts).items():
            r = record["offered"]
            rows.append([name,r["alerts"],r["correct"],r["correct_with_half_second"]])
        lines += ["", "### Reading the pass in flight", "",
                  "The forecast uses the first loose-ball observation after the opponent releases it. "
                  "Inkling can request a switch when another outfielder is at least 2.5 m closer to the "
                  "predicted receiver. Interceptions and restarts remain in the denominator.", "", *table(rows)]
    trials = [(study/"replay-results.json", "groups"), (study/"calibrated-switch/results.json", "candidates")]
    rows = [["Eight-second policy", "Fixtures", "Decisions", "Switches", "Goals against", "Stable regains",
             "Opponent box entries"], ["---", "---", "---:", "---:", "---:", "---:", "---:"]]
    titles = {"usual":"Original player","switch":"Forced switch","anticipate":"Anticipate the shot",
              "keep_shape":"Preserve shape","show_probability":"Show calibrated chance","confident_only":"Ask above 65%"}
    for path, key in trials:
        if path.exists():
            for name, r in read(path).items():
                for arm, totals in r[key].items():
                    rows.append([f"[{titles[arm]}]({path.relative_to(TRIALS)})",name,r["positions"],totals["switches"],
                                 totals["goals_against"],totals["stable_regain_by_8s"],totals["their_box_entry"]])
    if len(rows)>2:
        lines += ["", *table(rows), "",
                  "Only the forced-switch row prescribes a button. Each coaching row uses Inkling’s actual "
                  "choice scored across both menu orders. Follow-up decisions come from the usual hosted player."]
    model = study/"interception-risk/results.json"
    if model.is_file() and "public" in (groups:=read(model)):
        rows = [["Completion estimate", "Opportunities","Original Brier error","Revised Brier error",
                 "Correct above threshold"],["---","---:","---:","---:","---:"]]
        for name in ("tune","public","held"):
            r=groups[name]["offered"]
            rows.append([name,r["cases"],f'{r["base_brier"]:.3f}',f'{r["model_brier"]:.3f}',
                         f'{r["selected_correct"]}/{r["selected"]}'])
        lines += ["", *table(rows), "",
                  "Brier error is the mean squared difference between the estimated probability and the actual "
                  "reception. Lower is better. The cutoff was selected on 20 tuning matches following 80 training "
                  f'matches. [Forecast details]({model.relative_to(TRIALS)})']
    handoff = study/"native-handoff-forecast/results.json"
    if handoff.is_file():
        rows = [["Switch assignment forecast","Switch opportunities","Right shirt","Right shirt in top two",
                 "Closest marker selected when predicted ≥65%"],["---","---:","---:","---:","---:"]]
        for name, candidates in read(handoff).items():
            v=candidates["flight"]["offered"]
            rows.append([name,v["cases"],v["exact"],v["top_two"],f'{v.get("confident_selected",0)}/{v.get("confident",0)}'])
        lines += ["", *table(rows), "", "Training uses real one-tick switch forks on 60 Hard fixtures. "
                  f'[Native switch labels and independent outcomes]({handoff.relative_to(TRIALS)})']
    return lines


def first_touch_choices(records):
    totals = Counter()
    for r in records:
        outcomes = {k:v["outcomes"] for k,v in r["arms"].items()}
        totals.update(turnover_counts(outcomes,r["choices"]["usual"],r["choices"]["hosted"]))
    return totals


def regain_sequences():
    study = TRIALS/"defender-trailing-ball-v1"
    path = study/"regain-sequences/current/summary.json"
    if not path.is_file():
        return []
    lines = ["", "## First touch after winning the ball in our half at 0–0", "",
             "Each opportunity starts when the controlled player wins possession from the opponent in open play. "
             "A secure outlet requires one teammate to hold the ball for three consecutive observations. A "
             "controlled exit requires our team to reach the opposing half before a loss or stoppage.", ""]
    rows = [["Fixtures", "Games", "Regains", "Lost by 1 s", "Lost by 3 s", "Secure outlet by 3 s",
             "Controlled exit by 8 s", "Opening goals after a regain and loss within 8 s"],
            ["---","---:","---:","---:","---:","---:","---:","---:"]]
    for name, r in read(path)["sets"].items():
        v = r["groups"]["scoreless"]
        n = v["opportunities"]
        opening = r["opening"]
        rows.append([f'[{name}]({(path.parent/(name+".json")).relative_to(TRIALS)})',r["matches"],n,
                     *[f'{v.get(k,0)}/{n}' if n else "—" for k in ("lost_1s","lost_3s","secure_outlet_3s","controlled_exit_8s")],
                     f'{opening.get("after_measured_regain_and_loss_8s",0)}/{opening["theirs"]}' if opening.get("theirs") else "—"])
    lines += table(rows)
    paired = study/"scoreless-first-touch-outlet/results.json"
    if paired.is_file():
        rows = [["Paired first touch", "Fixture set", "Situations", "Passes chosen", "Lost by 3 s", "Secure outlet by 3 s", "Goals against"],
                ["---","---","---:","---:","---:","---:","---:"]]
        for name,r in read(paired).items():
            a,b = (r["groups"][k] for k in ("usual","hosted"))
            rows.append(["Carry and outlet space", name, r["situations"], b.get("changed",0),
                         *[f'{a.get(k,0)} → {b.get(k,0)}' for k in ("lost_3s","secure_outlet_3s","goals_against")]])
        approach = paired.parent/"approach-and-body/results.json"
        if approach.is_file():
            for name,r in read(approach).items():
                a,b = r["original"],r["with_approach"]
                rows.append([f'[Add rival approach and body motion]({approach.relative_to(TRIALS)})',name,r["situations"],
                             b.get("changed",0),*[f'{a.get(k,0)} → {b.get(k,0)}'
                             for k in ("lost_3s","secure_outlet_3s","goals_against")]])
        lines += ["", "Inkling compares its intended carry with an aimed ground pass from the identical "
                  f'position. Each button is followed for eight seconds. [Replay outcomes]({paired.relative_to(TRIALS)})',
                  "", *table(rows)]
        rows = [["Fixtures","Both buttons lost the ball","Only one button lost it","Inkling avoided loss in those cases",
                 "Losses prevented","Losses introduced"],["---","---:","---:","---:","---:","---:"]]
        for name,r in read(paired).items():
            records = [rec for f in sorted((paired.parent/name).glob("seed-*.json")) for rec in read(f)["records"]]
            if len(records) != r["situations"]:
                raise ValueError("Incomplete first-touch replay records")
            counts = first_touch_choices(records)
            n = counts["sensitive"]
            rows.append([name, counts["both_lost"], n, f'{counts["chosen_safe"]}/{n}' if n else "—",
                         counts["prevented"],counts["introduced"]])
        lines += ["", "For the carry-and-outlet-space prompt, the paired outcomes show which decisions mattered.", "",
                  *table(rows), "",
                  "A loss means opponent control within three seconds before a stoppage. The last two columns "
                  "compare Inkling’s new choice with its original carry from the same match state."]
        coaching = paired.parent/"coaching/results.json"
        if coaching.exists():
            trial = read(coaching)
            rows = [["Public coaching exam","Passes chosen","Lost by 3 s","Secure outlets","Controlled exits","Goals against"],
                    ["---","---:","---:","---:","---:","---:"]]
            for label, v in trial["public"].items():
                rows.append([f'[{label.replace("-", " ")}]({(coaching.parent/(label+".txt")).relative_to(TRIALS)})',
                             v["changes"],*[v["counts"][k] for k in ("lost_3s","secure_outlet_3s","controlled_exit_8s","goals_against")]])
            lines += ["", *table(rows), "", f'[Prompt selection and replay scores]({coaching.relative_to(TRIALS)})']
    timing = path.parent/"next-tick-loss/results.json"
    if timing.is_file():
        lines += ["", "### Could a different button prevent an immediate loss?", "",
                  "These regains were lost on the very next 0.1 s observation. For each timing, try every enabled "
                  "native input once, then replay the original inputs. Credit requires our team to control the ball "
                  "at both the original regain and the deadline. The 0.3 s column requires continuous control. "
                  f'[All timings and native replay records]({timing.relative_to(TRIALS)})', ""]
        rows = [["When the input changed","Fixtures","Immediate losses tested","Could retain at 0.1 s",
                 "Could hold through 0.3 s"],["---","---","---:","---:","---:"]]
        for name, group in read(timing).items():
            for offset,v in group["by_offset"].items():
                label = "At the regain" if offset=="0" else f'{-int(offset)/10:.1f} s before'
                rows.append([label,name,v.get("cases",0),v.get("any_retained_next_tick",0),
                             v.get("any_retained_through_03s",0)])
        lines += table(rows)
    warning = path.parent/"approach-warning/results.json"
    if warning.is_file():
        lines += ["", "### Can Inkling see the regain coming?", "",
                  "The cue looks up to four ticks ahead using the visible ball, carrier and defender movement. "
                  "An alert succeeds when the same controlled player wins the ball in that window. Alerts are "
                  f'spaced by at least five ticks. [Alert times and actual regains]({warning.relative_to(TRIALS)})', ""]
        rows = [["Live cue", "Fixtures", "Correct warnings", "Regains covered", "Immediate losses warned about"],
                ["---","---","---:","---:","---:"]]
        warning_sets = read(warning)["sets"]
        for name,r in warning_sets.items():
            rows.append(["Existing approach cue",name,f'{r["hits"]}/{r["alerts"]}',
                         f'{r["covered"]}/{r["eligible"]}',f'{r["immediate_covered"]}/{r["immediate"]}'])
        learned = path.parent/"learned-approach-warning/results.json"
        if learned.is_file():
            for name,item in read(learned).items():
                if name in warning_sets:
                    r = item["learned"]
                    totals = warning_sets[name]
                    rows.append([f'[Learned approach cue]({learned.relative_to(TRIALS)})',name,f'{r["hits"]}/{r["alerts"]}',
                                 f'{r["covered"]}/{totals["eligible"]}',f'{r["immediate_covered"]}/{totals["immediate"]}'])
        lines += table(rows)
        early = learned.parent/"pre-contact-outlet/results.json"
        if early.exists():
            rows = [["Fixtures","Situations","Early passes chosen","Regains by 0.4 s","Our control ticks over 3 s",
                     "Secure outlets by 3 s","Goals against"],["---","---:","---:","---:","---:","---:","---:"]]
            for name,r in read(early).items():
                a,b = (r["groups"][k] for k in ("usual","hosted"))
                rows.append([name,r["situations"],b.get("changes",0),
                             *[f'{a.get(k,0)} → {b.get(k,0)}' for k in
                               ("won_by_04s","controlled_ticks_3s","secure_outlet_3s","goals_against")]])
            lines += ["", "Inkling then chose whether to prepare a pass before a predicted regain. This comparison "
                      f'uses the first eligible alert per fixture, including false alarms. [Native replays]({early.relative_to(TRIALS)})',
                      "", *table(rows)]
    return lines


def first_goal_defense():
    study = TRIALS/"protect-clean-lead-v1"
    lines = []
    defense = study/"prevent-the-first-goal/results.json"
    if defense.is_file():
        lines += ["", "## When can one input still prevent the first goal?", "",
                  "Each position led to an opposing shot and the first goal against in the original match. "
                  "Counts show how many times the new input kept the ball out through two seconds after the "
                  f'original goal, or the final whistle. [Timed native replays]({defense.relative_to(TRIALS)})', ""]
        rows = [["Time of input","Goals tested","Any control","Any direction","Switch","Slide","Controlled press","Teammate press"],
                ["---","---:","---:","---:","---:","---:","---:","---:"]]
        for timing, counts in read(defense)["outcomes"].items():
            label = "Receiver's first control" if timing=="receipt" else ("Shot contact" if timing=="0" else f'{-int(timing)/10:g} s before shot')
            rows.append([label,*[counts[k] for k in ("cases","any_control","any_direction","switch","slide","pressure","team_pressure")]])
        lines += table(rows)
    parent = TRIALS/"defender-trailing-ball-v1"
    variants = (("goal-side-approach","Aim goal-side before a contested touch","Public"),
                ("follow-goal-side-approach","Reassess the goal-side run for three further ticks","Public"),
                ("fresh-regain-shot","Reconsider a shot toward our goal on first control","Public"),
                ("fresh-regain-shot-confirmation","Reconsider a shot toward our goal on first control","Fresh"))
    rows = [["Coaching on top of the lead-protecting player","Fixtures","Changed matches","Wins","Clean wins","Goals for","Goals against"],
            ["---","---","---:","---:","---:","---:","---:"]]
    for name, label, group in variants:
        card = parent/("full-matches-"+name)/"scorecard.json"
        if card.is_file():
            r = read(card)
            a,b=(r["totals"][arm] for arm in ("current","challenger"))
            rows.append([f'[{label}]({card.relative_to(TRIALS)})',group,r["changed_matches"],
                         *[f'{a[k]} → {b[k]}' for k in ("wins","clean_wins","goals_for","goals_against")]])
    if len(rows)>2:
        lines += ["", "### Do the changes hold up through full time?", "", *table(rows)]
    census = parent/"full-matches-fresh-regain-shot-census/census.json"
    if census.is_file():
        lines += ["", "### How often does the first-touch coaching change an incumbent match?", "",
                  "Each included match has the same Hard scenario, checkpoint and decision-code fingerprints "
                  "as the incumbent. An unchanged match counts in the denominator. "
                  f'[Full-match comparisons]({census.relative_to(TRIALS)})', ""]
        rows = [["Fixtures","Matches","Prompt offered","Changed matches","Wins","Clean wins","Goals for","Goals against"],
                ["---","---:","---:","---:","---:","---:","---:","---:"]]
        for group,r in read(census).items():
            a,b=(r["totals"][arm] for arm in ("current","challenger"))
            rows.append([group.replace("_"," "),r["matches"],r["offered"],r["changed_matches"],
                         *[f'{a[k]} → {b[k]}' for k in ("wins","clean_wins","goals_for","goals_against")]])
        lines += table(rows)
    for path in sorted(TRIALS.glob("*/danger-receipts/*/summary.json")):
        report = read(path)
        lines += ["", "## What happens when another opponent receives centrally near our goal?", "",
                  f'The trigger found {report["groups"]["all"]["receipts"]} nonoverlapping receipts with a full '
                  f'five-second window in {report["matches_with_receipts"]} of {report["matches"]} matches. '
                  f'{report["censored"]} further receipts were too close to full time. '
                  "A secure regain requires three consecutive observations of team control. "
                  "Goals prevented and introduced compare each choice with the usual action at the same receipt. "
                  f'[Per-match replays and scorecard]({path.relative_to(TRIALS)})', ""]
        rows = [["Shooting lane","Choice","Receipts","Secure regains","Goals conceded","Prevented","Introduced"],
                ["---","---","---:","---:","---:","---:","---:"]]
        for label, group in report["groups"].items():
            for arm, v in group["arms"].items():
                rows.append([label,arm.replace("_"," "),group["receipts"],v["secure_regains"],v.get("conceded",0),
                             v.get("goals_prevented",0),v.get("goals_introduced",0)])
        lines += table(rows)
    selected = study/"danger-receipts/closer-teammate/scorecard.json"
    if selected.exists() and "archived" in read(selected):
        lines += ["", "### Switch when another outfielder is at least two metres closer", "",
                  "The public fixtures use the lead-protecting player. The separate archived fixtures use the "
                  "incumbent. On eligible receipts Inkling chose between continuing its movement and switching. "
                  f'[Choices and paired outcomes]({selected.relative_to(TRIALS)})', ""]
        rows = [["Fixtures","Receipts","Eligible","Switches chosen","Secure regains","Goals conceded","Prevented","Introduced"],
                ["---","---:","---:","---:","---:","---:","---:","---:"]]
        for group,r in read(selected).items():
            a,b=(r["totals"][arm] for arm in ("usual","hosted"))
            rows.append([group,b["receipts"],r["eligible"],b["changed"],
                         f'{a["secure_regains"]} → {b["secure_regains"]}',f'{a["goals_against"]} → {b["goals_against"]}',
                         b["goals_prevented"],b["goals_introduced"]])
        lines += table(rows)
    plans = study/"danger-receipts/defensive-plan-letters/results.json"
    advice = study/"danger-receipts/keep-or-change/compare-paired-outcomes/results.json"
    if plans.exists():
        lines += ["", "### Does Inkling recognize when to keep the current run?", "",
                  "Each of four plans occupied every answer letter and every display position. The stricter "
                  "version kept the original run unless all four versions favored the same change. "
                  f'[Choices by position]({plans.relative_to(TRIALS)})', ""]
        rows = [["Context","Fixtures","Receipts","Changed plan","Secure regains","Goals conceded","Saved","Introduced"],
                ["---","---","---:","---:","---:","---:","---:","---:"]]
        for source,rules in ((plans,{"mean":"Mean across labels","unanimous":"Agreement across labels"}),
                             (advice,{"inkling":"Show paired historical outcomes"})):
            if source.is_file():
                for group,results in read(source).items():
                    for rule,title in rules.items():
                        r=results[rule]
                        rows.append([f'[{title}]({source.relative_to(TRIALS)})',group,r["cases"],r["changed"],
                                     f'{r["original_regains"]} → {r["regains"]}',f'{r["before"]} → {r["after"]}',
                                     r["prevented"],r["introduced"]])
        for source, title in ((plans.parent/"state-preferences/results.json", "Adjust for the usual preference for each plan"),
                              (advice.parent.parent/"results.json", "Predict the benefit of switching from similar replays")):
            if source.exists():
                for group in ("public", "archived"):
                    r = read(source)["sets"][group]
                    rows.append([f'[{title}]({source.relative_to(TRIALS)})', group, r["cases"], r["changed"],
                                 f'{r["original_regains"]} → {r["regains"]}', f'{r["before"]} → {r["after"]}',
                                 r["prevented"], r["introduced"]])
        live_wording = advice.with_name("live-prompt.json")
        if live_wording.exists():
            for group, r in read(live_wording).items():
                rows.append([f'[Historical outcomes with live-match wording]({live_wording.relative_to(TRIALS)})', group,
                             r["cases"], r["changed"], f'{r["original_regains"]} → {r["regains"]}',
                             f'{r["before"]} → {r["after"]}', r["prevented"], r["introduced"]])
        lines += table(rows)
    receipt_matches = [(label, parent/("full-matches-"+policy)/"scorecard.json") for label, policy in
                       (("Public","matched-receipt-advice"), ("Separate archive","matched-receipt-advice-archive"),
                        ("Fresh confirmation","matched-receipt-advice-confirmation"))]
    if any(path.is_file() for _, path in receipt_matches):
        lines += ["", "### Historical replay evidence in full Hard matches", "",
                  "Inkling sees how its regular action and one alternative fared in similar positions. "
                  "It can reassess an active press after 0.4 seconds and choose whether to release it.", ""]
        rows = [["Fixtures","Matches","Changed matches","Wins","Clean wins","Goals for","Goals against"],
                ["---","---:","---:","---:","---:","---:","---:"]]
        for group, path in receipt_matches:
            if path.is_file():
                r = read(path)
                a, b = (r["totals"][k] for k in ("current", "challenger"))
                rows.append([f'[{group}]({path.relative_to(TRIALS)})',r["matches"],r["changed_matches"],
                             *[f'{a[k]} → {b[k]}' for k in ("wins","clean_wins","goals_for","goals_against")]])
        lines += table(rows)
        for group, path in receipt_matches:
            if not path.is_file():
                continue
            held = {"b":"teammate_pressure_after", "c":"pressure_after"}
            confirmed = Counter()
            policy = path.parent.name.removeprefix("full-matches-")
            release_times = []
            for record in (path.parent/policy).glob("seed-*.json"):
                decisions = read(record)["records"][0]["receipt_choices"]
                press = None
                for entry in decisions:
                    button = entry["choice"]
                    if button in held:
                        confirmed["requests"] += 1
                        confirmed["held"] += int(entry[held[button]])
                        press = (button,entry["tick"])
                    elif button.lower() in held:
                        confirmed["releases"] += 1
                        confirmed["released"] += int(not entry[held[button.lower()]])
                        if press and press[0] == button.lower():
                            release_times.append(entry["tick"]-press[1])
                        press = None
            lines += ["", f'{group} native input check. The engine held pressure immediately after '
                      f'{confirmed["held"]}/{confirmed["requests"]} requests and cleared it immediately after '
                      f'{confirmed["released"]}/{confirmed["releases"]} release requests.']
            if release_times:
                lines += ["", f'Of {len(release_times)} presses with an explicit matched release, '
                          f'{release_times.count(4)} lasted 0.4 seconds. The longest lasted {max(release_times)/10:.1f} seconds.']
    speed = study/"braking-on-the-actual-approach/results.json"
    timing = speed.with_name("alert-timing.json")
    full_speed = [(g,parent/("full-matches-"+p)/"scorecard.json") for g,p in
                  (("Public","brake-at-duel"),("Separate archive","brake-at-duel-archive"),
                   ("Public with speed reassessment","reassess-duel-speed"),
                   ("Separate archive with speed reassessment","reassess-duel-speed-archive"),
                   ("Fresh confirmation with speed reassessment","reassess-duel-speed-confirmation"))]
    if timing.exists() or speed.exists() or any(p.exists() for _,p in full_speed):
        lines += ["","## Easing off sprint near the carrier",""]
        if timing.exists():
            r = read(timing)
            totals = r["totals"]
            lines += [f'The sprint prompt appeared in the last 1.2 seconds up to shot contact on '
                      f'{totals["with_alert_in_last_12_ticks"]}/{totals["opposing_shots"]} opposing shots that ended '
                      f'a clean sheet. Across all {totals["matches"]} matches, {totals["alerts_followed_by_first_concession_5s"]} '
                      f'of {totals["complete_five_seconds"]} prompts with five seconds of follow-up preceded a first concession '
                      f'within that time. [Alert times and exact-tick comparisons]({timing.relative_to(TRIALS)})', ""]
            rows = [["Time before shot", "Goals avoided by releasing sprint", "Position met prompt conditions among saves",
                     "Prompt actually shown at this tick among saves"], ["---", "---:", "---:", "---:"]]
            for offset, v in r["by_offset"].items():
                rows.append([f'{-int(offset)/10:g} s', f'{v["release_saved"]}/{v["cases"]}',
                             v["saved_and_live_eligible"], v["saved_and_prompt_shown"]])
            lines += table(rows)
            if "handovers" in r:
                h = r["handovers"]
                lines += ["", f'Reopening the prompt after a change of defender, carrier or close contact increased '
                          f'coverage to {h["with_alert_in_last_12_ticks"]}/{totals["opposing_shots"]} shots in that window '
                          f'and increased the total prompt count from {totals["alerts"]} to {h["alerts"]}.']
        displaced = parent/"full-matches-switch-upfield-player/observed-transition.json"
        if displaced.is_file():
            r=read(displaced)
            a,b=(r["arms"][k] for k in ("usual","switch"))
            e=r["cue"]
            lines += ["","### Switching when a forward is stranded upfield","",
                      f'On a scoring attack in seed {r["seed"]}, @ #{e["active"]} was {e["gap"]:.1f} m from the '
                      f'ball at input {r["tick"]}. The closest other outfielder was #{e["shirt"]}, '
                      f'{e["near"]:.1f} m away. One switch gave control to #{b["first_shirt"]}, '
                      f'{b["first_gap"]:.1f} m from the ball on the next tick. Keeping the usual input left '
                      f'@ #{a["first_shirt"]} at {a["first_gap"]:.1f} m. With the remaining buttons fixed, '
                      f'the eight-second goal counts against were {int(a["conceded"])} and {int(b["conceded"])}. '
                      f'[Paired replay and idle control]({displaced.relative_to(TRIALS)})']
            clip=displaced.parent/"switching-to-the-breakaway.mp4"
            if clip.is_file():
                lines+=["",f'[Watch the two inputs in the native 3D replay]({clip.relative_to(TRIALS)})']
            switched=displaced.parent/"switch-outcomes.json"
            if switched.is_file():
                r=read(switched)
                contrasts=r["first_differences"]
                reached=sum(e["switch"]["first_shirt"]==e["expected_nearest"] for e in contrasts)
                a,b=(sum(e[k]["regain"] is not None for e in contrasts) for k in ("usual","switch"))
                lines+=["",f'In {len(contrasts)} games the first extra switch put the expected closest shirt '
                        f'under control {reached} times. Eight-second recoveries {a} → {b}. '
                        f'[First live differences and results excluding the coaching match]({switched.relative_to(TRIALS)})']
            for group,suffix in (("public",""),("archived","-archive")):
                timing=parent/"full-matches-reassess-duel-speed/loose-ball-switch-timing"/(group+"-result.json")
                if timing.is_file():
                    rr=read(timing)
                    r=rr["slices"]["all"]
                    a,b=(r["arms"][k] for k in ("wait","now"))
                    vanished=rr["slices"]["warning disappeared"]["situations"]
                    lines+=["",f'Across {r["situations"]} loose-ball transitions on {group} fixtures, {vanished} '
                            f'lost the original fourth-observation warning. Switching on the first observation '
                            f'changed eight-second regains {a["regains"]} → {b["regains"]} and goals conceded '
                            f'{a["goals_against"]} → {b["goals_against"]}. '
                            f'[Replayed switch timing]({timing.relative_to(TRIALS)})']
                    race=timing.parent/"read-the-race"/timing.name
                    if race.is_file():
                        rr=read(race)
                        for follow,r in rr["totals"].items():
                            a,b=(r["arms"][k] for k in ("usual","selected"))
                            lines+=["",f'On {r["cases"]} {group} switch opportunities with {follow} play, '
                                    f'showing both teams’ projected paths led Inkling to switch {b["switches"]} times. '
                                    f'Compared with the original control, secure regains {a["regains"]} → '
                                    f'{b["regains"]}, goals against {a["conceded"]} → {b["conceded"]}. '
                                    f'[Race decisions]({race.relative_to(TRIALS)})']
                    forecast=timing.parent/"next-control/opponent/switch-decision"/timing.name
                    if forecast.is_file():
                        live=read(forecast)["arms"]["live"]
                        a,b=live["usual"],live["selected"]
                        lines+=["", f'With first-touch forecasts on {a["cases"]} {group} live switch decisions, '
                               f'Inkling switched {b["switched"]} times. Eight-second regains '
                               f'{a["regains"]} → {b["regains"]}, goals conceded '
                               f'{a["goals_against"]} → {b["goals_against"]}. '
                               f'[Decisions and paired outcomes]({forecast.relative_to(TRIALS)})']
                limited=parent/("full-matches-switch-for-loose-ball"+suffix)/"against-sprint-player.json"
                if limited.is_file():
                    d=read(limited)
                    a,b=(d["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'Restricting the offer to a loose ball travelling toward our goal on '
                            f'{d["matches"]} {group} games gave wins {a["wins"]} → {b["wins"]}, clean wins '
                            f'{a["clean_wins"]} → {b["clean_wins"]}, goals for {a["goals_for"]} → {b["goals_for"]} '
                            f'and goals against {a["goals_against"]} → {b["goals_against"]}. [Paired matches]({limited.relative_to(TRIALS)})']
                first=limited.parent/"first-switch-outcomes.json"
                if first.is_file():
                    r=read(first)
                    a,b=(r["arms"][k] for k in ("usual","switched"))
                    lines+=["",f'At the first additional loose-ball switch in {r["first_switches"]} {group} '
                            f'matches, the native game selected the anticipated shirt {r["received_expected_shirt"]} '
                            f'times. Secure recoveries within eight seconds {a["regained"]} → {b["regained"]}. '
                            f'Across the full fixtures, {r["clean_wins"]["gained"]} clean wins were gained and '
                            f'{r["clean_wins"]["lost"]} lost. [Shirt and recovery on each switch]({first.relative_to(TRIALS)})']
                    if group=="public":
                        a,b=(r["excluding_coaching_seed"][k] for k in ("current","challenger"))
                        lines+=["",f'Excluding the match that inspired the switch leaves 39 public matches. '
                                f'Clean wins changed {a["clean_wins"]} → {b["clean_wins"]} and goals against '
                                f'{a["goals_against"]} → {b["goals_against"]}.']
            for group,suffix in (("Public",""),("Separate archive","-archive")):
                card=parent/("full-matches-switch-upfield-player"+suffix)/"against-sprint-player.json"
                if card.is_file():
                    data=read(card)
                    a,b=(data["totals"][arm] for arm in ("current","challenger"))
                    lines += ["",f'{group}, {data["matches"]} full matches against the sprint player. '
                              f'Wins {a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → {b["clean_wins"]}, '
                              f'goals for {a["goals_for"]} → {b["goals_for"]}, goals against {a["goals_against"]} '
                              f'→ {b["goals_against"]}. [All seed pairs]({card.relative_to(TRIALS)})']
        if speed.exists():
            r=read(speed)
            lines += ["The controlled outfielder is sprinting within five metres of the ball. Compare each "
                      "intervention with the same subsequent buttons for five seconds. The two-input variant "
                      f'restarts sprint after 0.6 seconds. [Matched native trajectories]({speed.relative_to(TRIALS)})', ""]
            rows=[["Action","Duels","Secure regains","Goals against","Saved","Introduced"],
                  ["---","---:","---:","---:","---:","---:"]]
            for k,v in r["arms"].items():
                rows.append([k.replace("_"," "),v["cases"],v["regains"],v["conceded"],v["saved"],v["introduced"]])
            lines+=table(rows)
        turns = parent/"turn-before-braking/results.json"
        if turns.is_file():
            result = read(turns)
            lines += ["", f'In {result["turns"]} duels across {result["matches"]} separate fixtures, '
                      "Inkling requested a different heading while sprinting. The two-step alternatives execute the "
                      f'turn first, then substitute the second button in the {result["followup_eligible"]} '
                      f'positions where it still applies. [Replay records]({turns.relative_to(TRIALS)})', ""]
            rows = [["Action sequence","Goals conceded within 5 s","Goals prevented / introduced","Secure regains"],
                    ["---","---:","---:","---:"]]
            for name, arm in result["arms"].items():
                rows.append([name.replace("_"," "), arm["conceded"], f'{arm["prevented"]} / {arm["introduced"]}',arm["regains"]])
            lines += table(rows)
        heading = speed.parent/"read-the-cost-of-a-turn/results.json"
        if heading.is_file():
            lines += ["", "Inkling sees the cost of retaining its current heading when the proposed button would turn. "
                      f'[Decisions and control outcomes]({heading.relative_to(TRIALS)})', ""]
            rows = [["Fixture group","Situations","Releases, existing / revised","Goals against, usual / existing / revised",
                     "Regains, usual / existing / revised"], ["---","---:","---:","---:","---:"]]
            for label,cases in read(heading).items():
                a,b,c=(cases["all"][k] for k in ("usual","existing","turn_cost"))
                rows.append([label,a["cases"],f'{b["releases"]} / {c["releases"]}',
                             f'{a["conceded"]} / {b["conceded"]} / {c["conceded"]}',
                             f'{a["regains"]} / {b["regains"]} / {c["regains"]}'])
            lines += table(rows)
        matched = turns.parent/"matched-sprint-returns/results.json"
        if matched.is_file():
            lines += ["","### Steering while sprinting","",
                      "Inkling sees five-second outcomes from eight similar positions in eight other matches. "
                      f'[Choices and reference outcomes]({matched.relative_to(TRIALS)})',""]
            rows = [["Starting player","Duels","Choice","Goals conceded","Secure regains"],
                    ["---","---:","---","---:","---:"]]
            for group,arms in read(matched).items():
                label = "Incumbent" if group=="separate_turns" else "Lead-protection player"
                for key,description in (("usual","Original steering"),("speed_prompt","Sprint prompt"),
                                        ("matched_prompt","Sprint prompt with similar plays")):
                    v=arms[key]
                    rows.append([label,v["duels"],description,v["conceded"],v["regains"]])
            lines += table(rows)
        for group in ("public","archived"):
            releases = parent/f"full-matches-reassess-duel-speed/all-releases/{group}-result.json"
            if releases.is_file():
                r=read(releases)
                arms=r["scores"]
                lines += ["",f'On {arms["released"]["events"]} actual sprint releases in {r["matches"]} {group} '
                          "matches, the model could retain sprint after seeing closing speed. Across eight-second "
                          f'continuations, goals conceded {arms["released"]["conceded"]} → {arms["coached"]["conceded"]}, '
                          f'secure regains {arms["released"]["regains"]} → {arms["coached"]["regains"]}. '
                          f'Overlapping windows can include the same goal. [Replay outcomes]({releases.relative_to(TRIALS)})']
        speed_study = parent/"full-matches-reassess-duel-speed"
        for group in ("public","archived"):
            path = speed_study/"steer-after-release"/(group+"-result.json")
            if path.is_file():
                r = read(path)
                usual,chosen = (r["arms"][k] for k in ("usual","inkling"))
                lines += ["",f'In {r["matches"]} {group} matches, {r["interrupted"]} of {usual["releases"]} '
                          f'evaluable sprint releases displaced a change of direction. On the next input, '
                          f'{r["offered"]} still offered a distinct turn to the same defender. Inkling took it '
                          f'{chosen["changed"]} times. Eight-second goals against {usual["conceded"]} → '
                          f'{chosen["conceded"]}, secure recoveries {usual["regains"]} → {chosen["regains"]}. '
                          f'[Paired inputs, including the idle control]({path.relative_to(TRIALS)})']
        census = speed_study/"first-goal-threats/results.json"
        if census.is_file():
            lines += ["","### What preceded the sprint player's first concession?","",
                      "The native replay identifies the last deliberate kick within five seconds of the first goal "
                      "against. Each shot comparison includes opposition shots taken while the clean sheet was intact. "
                      "A screen means an outfielder was between the shooter and the middle of our goal, within "
                      "two metres of the shot line and six metres of the shooter.",""]
            rows = [["Fixtures","Games","Games conceding","Last deliberate kick","First box control on scoring attack"],
                    ["---","---:","---:","---","---"]]
            exposure = [["Fixtures","At 0.4 s before the kick","Shots","Led to the first concession"],
                        ["---","---","---:","---:"]]
            for group,r in read(census).items():
                counts = lambda c: ", ".join(f"{n} {tag}" for tag,n in sorted(c.items()))
                rows.append([group,r["matches"],r["first_concessions"],counts(r["last_kick"]),counts(r["box_entry"])])
                for tag in ("all","shooter on ball at -0.4s","shooter off ball at -0.4s","screen at -0.4s",
                            "no screen at -0.4s","@ within 4 m at -0.4s","@ beyond 4 m at -0.4s"):
                    g=r["shot_exposure"].get(tag,{})
                    exposure.append([group,tag.replace(" at -0.4s",""),g.get("shots",0),g.get("first_concessions",0)])
            lines += table(rows)+["",*table(exposure),"",f'[All first concessions and shot counts]({census.relative_to(TRIALS)})']
            probability=census.parent/"shot-quality/results.json"
            if probability.is_file():
                r=read(probability)
                lines+=["",f'Leave-one-match-out prediction on {r["public"]["constant"]["shots"]} public shots '
                        f'selected the {r["selected"]} shot-risk model. On {r["archived"]["constant"]["shots"]} '
                        f'archived shots its Brier score was {r["archived"][r["selected"]]["brier"]:.3f}. '
                        f'[Goal probabilities, errors and calibration bands]({probability.relative_to(TRIALS)})']
                flight=probability.parent/"initial-flight/results.json"
                if flight.is_file():
                    rr=read(flight)
                    for group,v in rr["groups"].items():
                        a,b=v["constant"],v["flight"]
                        lines+=["",f'Using the ball flight one tick after physical contact covered {b["shots"]}/'
                                f'{v["total_shots"]} {group} shots and {b["goals"]}/{v["total_scoring"]} '
                                f'scoring shots. Brier error changed {a["brier"]:.3f} → {b["brier"]:.3f}. '
                                f'Predicted goals on those shots totaled {b["expected"]:.1f}. '
                                f'[Initial-flight calibration]({flight.relative_to(TRIALS)})']
            coverage=speed_study/"unopposed-carrier/warning-coverage/results.json"
            if coverage.is_file():
                for group,c in read(coverage).items():
                    lines+=["",f'On {group} fixtures the early-pressure prompt was available on the same attack '
                            f'before {c["goals_warned"]}/{c["scoring_shots"]} first scoring shots. '
                            f'{c["warnings_with_shot"]}/{c["warnings"]} warnings led to an opponent shot within '
                            f'six seconds before recovery or stoppage, with {c["censored"]} incomplete windows. '
                            f'[Warnings and missed goals]({coverage.relative_to(TRIALS)})']
            for group in ("public","archived"):
                attempts=[shot for path in (census.parent/group).glob("match-*.json")
                          for shot in read(path)["shots"] if shot["scoring"]]
                with_view=[(s,early) for s in attempts for early in s["reads"] if early["offset"]==4]
                distant=[(s,early) for s,early in with_view if early["nearest_gap"]>4]
                carrying=sum(e["carrier"]==[1,s["shirt"]] for s,e in distant)
                lines+=["",f'On {group} fixtures, every outfielder was more than four metres away 0.4 s before '
                        f'{len(distant)}/{len(with_view)} scoring shots with a recorded view. The shooter already '
                        f'held the ball on {carrying}/{len(distant)} of those shots.']
                path=speed_study/"unopposed-carrier"/(group+"-result.json")
                if path.is_file():
                    r=read(path)
                    a,b=(r["arms"][k] for k in ("usual","inkling"))
                    lines+=["",f'Across {r["events"]} unopposed central runs in {r["matches"]} games, Inkling '
                            f'sent @ {b["controlled_press"]} times and a teammate {b["teammate_press"]} times. '
                            f'Compared with the original input, attacks ending in a shot {a["shots"]} → {b["shots"]}, '
                            f'secure regains {a["secure_regains"]} → {b["secure_regains"]}, six-second goals against '
                            f'{a["conceded"]} → {b["conceded"]}. [Native pressure and releases]({path.relative_to(TRIALS)})']
                reach=path.parent/"reachable-press"/path.name
                if reach.is_file():
                    rr=read(reach)
                    a,b=(rr["arms"][k] for k in ("usual","reachable_chosen"))
                    lines+=["",f'Requiring the selected defender to be the closer defender and on course to '
                            f'come within two metres of the carrier kept {b["press"]} press choices across '
                            f'{rr["changed_matches"]} {group} matches. Compared with the original control, '
                            f'opposing shots {a["shots"]} → {b["shots"]}, secure regains '
                            f'{a["secure_regains"]} → {b["secure_regains"]}, goals conceded '
                            f'{a["conceded"]} → {b["conceded"]}. [Press timing]({reach.relative_to(TRIALS)})']
                live_press=parent/("full-matches-press-in-reach"+("-archive" if group=="archived" else ""))/"against-sprint-player.json"
                matched=path.parent/"matched-pressing-outcomes"/path.name
                if matched.is_file():
                    rr=read(matched)
                    a,b=(rr["arms"][k] for k in ("usual","ranked"))
                    lines+=["",f'Ranking the press using sixteen matched public fixtures changed the input in '
                            f'{rr["changed_matches"]} {group} games. Opponent shots {a["shots"]} → {b["shots"]}, '
                            f'secure regains {a["secure_regains"]} → {b["secure_regains"]}, goals conceded '
                            f'{a["conceded"]} → {b["conceded"]}. [Paired pressing evidence]({matched.relative_to(TRIALS)})']
                risk=path.parent/"shot-quality"/path.name
                if risk.is_file():
                    rr=read(risk)["all options observed"]
                    arms=rr["arms"]
                    lines+=["",f'On {rr["positions"]} {group} runs with fully observed shot outcomes for all '
                            f'four buttons, summed shot danger was {arms["usual"]["expected_on_observed"]:.1f} '
                            f'expected goals with ordinary play, {arms["controlled"]["expected_on_observed"]:.1f} '
                            f'with controlled pressure and {arms["teammate"]["expected_on_observed"]:.1f} with '
                            f'teammate pressure. [Shot flights after pressing]({risk.relative_to(TRIALS)})']
                if live_press.is_file():
                    rr=read(live_press)
                    a,b=(rr["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'Reachable pressure with live follow-up over {rr["matches"]} full {group} games '
                            f'changed wins {a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → '
                            f'{b["clean_wins"]}, goals scored {a["goals_for"]} → {b["goals_for"]}, and goals '
                            f'conceded {a["goals_against"]} → {b["goals_against"]}. '
                            f'[Paired full matches]({live_press.relative_to(TRIALS)})']
                release=parent/("full-matches-review-the-press-target"+("-archive" if group=="archived" else ""))
                for source,other in ((release/"against-previous-release.json","the original release decision"),
                                     (release/"against-sprint-player.json","the sprint player")):
                    if source.is_file():
                        rr=read(source)
                        a,b=(rr["totals"][k] for k in ("current","challenger"))
                        lines+=["",f'Rechecking who now has the ball versus {other} across {rr["matches"]} '
                                f'{group} matches changed wins {a["wins"]} → {b["wins"]}, clean wins '
                                f'{a["clean_wins"]} → {b["clean_wins"]}, goals scored {a["goals_for"]} → '
                                f'{b["goals_for"]} and goals conceded {a["goals_against"]} → {b["goals_against"]}. '
                                f'[Full matches]({source.relative_to(TRIALS)})']
                cover=path.parent/"goal-side-cover"/path.name
                if cover.is_file():
                    r=read(cover)
                    a,b=(r["arms"][k] for k in ("usual","inkling"))
                    lines+=["",f'On {r["offers"]} {group} runs with a new covering direction available, the '
                            f'defender reached the screen within 0.6 seconds on {a["screened"]} → {b["screened"]} '
                            f'plays. Opposing shots changed {a["shots"]} → {b["shots"]}, secure regains '
                            f'{a["regains"]} → {b["regains"]}, and goals conceded {a["conceded"]} → '
                            f'{b["conceded"]}. [Covering run replay]({cover.relative_to(TRIALS)})']
        restarts=speed_study/"free-kick-receivers/results.json"
        if restarts.is_file():
            lines+=["","### Which free kicks leave us exposed?","",
                    "The engine records the taker and intended receiver at kick contact. A teammate secures a "
                    "delivery by keeping team possession for five consecutive ticks before an opponent controls "
                    "the ball. The goals columns include the following twelve seconds. Each free kick starts "
                    "with the clean sheet intact.",""]
            rows=[["Fixtures","Own-half delivery","Kicks","Secured","Lost before securing","Goals for","Goals against"],
                  ["---","---","---:","---:","---:","---:","---:"]]
            for group,g in read(restarts).items():
                for tag in ("our own-half lob to #6","our own-half lob to another shirt","our other own-half kick"):
                    if tag in g["counts"]:
                        v=g["counts"][tag]
                        rows.append([group,tag,v["deliveries"],v["secured"],v["lost_early"],v["scored"],v["conceded"]])
            lines+=table(rows)+["",f'[All restarts, incomplete windows and actual recipients]({restarts.relative_to(TRIALS)})']
            for group in ("public","archived"):
                path=restarts.parent/"ground-or-lob"/(group+"-result.json")
                if path.is_file():
                    r=read(path)
                    a,b=(r["arms"][k] for k in ("usual","inkling"))
                    lines+=["",f'At {r["positions"]} {group} free kicks with a marked forward option and an open '
                            f'nearby outlet, Inkling chose a ground pass {b["changed"]} times. Actual ground kicks '
                            f'{a["actual_ground"]} → {b["actual_ground"]}, early losses {a["lost_before_secured"]} → '
                            f'{b["lost_before_secured"]}, secure receptions {a["secured"]} → {b["secured"]}, goals '
                            f'for {a["scored"]} → {b["scored"]}, goals against {a["conceded"]} → {b["conceded"]}. '
                            f'[Paired restarts]({path.relative_to(TRIALS)})']
                    ground=r["arms"]["ground"]
                    lines+=["",f'Playing a ground pass on every one of these {group} restarts gave '
                            f'{ground["lost_before_secured"]} early losses, {ground["scored"]} goals for and '
                            f'{ground["conceded"]} against in twelve seconds.']
                    numbers=path.parent/"balanced-labels"/path.name
                    if numbers.exists():
                        nr=read(numbers)
                        v=nr["arms"]["numbers"]
                        lines+=["",f'With both assignments of one-token numbered labels, the model agreed with '
                                f'itself on {nr["consistent_under_relabeling"]}/{nr["positions"]} {group} restarts '
                                f'and chose {v["ground_requests"]} ground balls by agreement. Early losses '
                                f'{v["lost_before_secured"]}, goals for {v["scored"]}, goals against '
                                f'{v["conceded"]}. [Label swap]({numbers.relative_to(TRIALS)})']
                    responding=path.parent/"reacting-receiver"/path.name
                    if responding.is_file():
                        rr=read(responding)
                        a,b,c=(rr["arms"][k] for k in ("usual","fixed","reacting"))
                        lines+=["",f'On {rr["positions"]} {group} restarts the ground-pass branch let Inkling play '
                                f'every subsequent input, and {rr["different_followup"]} branches changed the follow-up. '
                                'For the original lob, ground pass with the original follow-up, and ground pass '
                                f'with live follow-up respectively, goals for were {a["scored"]}, {b["scored"]}, '
                                f'{c["scored"]}, and goals against were {a["conceded"]}, {b["conceded"]}, '
                                f'{c["conceded"]}. [Verified branches]({responding.relative_to(TRIALS)})']
                        lines+=["",f'The engine targeted the named nearby outlet on {c["space_outlet"]} of the '
                                f'{c["ground"]} live ground kicks. Our team secured {c["secured"]} deliveries.']
                    paired=responding.parent/(group+"-paired-outcomes.json")
                    if paired.is_file():
                        rr=read(paired)
                        diffs=rr["slices"]["all"]["changes"]
                        loss,score=diffs["lost_before_secured"],diffs["scored"]
                        lines+=["",f'Those {rr["positions"]} restarts occurred in {rr["matches_with_opportunities"]} '
                                f'{group} matches. The live ground pass prevented {loss["removed"]} early '
                                f'losses and introduced {loss["added"]}. It produced {score["added"]} goals '
                                f'absent on the original branch and gave up {score["removed"]} original scoring '
                                f'outcomes. [Paired counts and match-resampled intervals]({paired.relative_to(TRIALS)})']
                        ranking=rr.get("action_ranking")
                        if ranking:
                            choices=ranking["choices"]
                            lines+=["",f'Using both outcomes in hindsight, the lob ranks higher at '
                                    f'{choices.get("loft better",0)} {group} restarts, the live ground pass at '
                                    f'{choices.get("ground better",0)}, and {choices.get("equal",0)} are tied. '
                                    'Rank by goal difference, then fewer goals conceded, then avoiding an early '
                                    'loss and securing possession.']
                    rule=responding.parent/"ranked-by-position"/path.name
                    if rule.is_file():
                        rr=read(rule)
                        a,b=rr["arms"]["always_ground"],rr["arms"]["ranked"]
                        method="leaving out each entire fixture" if group=="public" else "using the frozen public rule"
                        lines+=["",f'A one-condition pass ranking on {rr["positions"]} {group} restarts, {method}, '
                                f'selected {b["lofts"]} lobs. Compared with always playing the live ground pass, '
                                f'goals for {a["scored"]} → {b["scored"]}, goals against {a["conceded"]} → '
                                f'{b["conceded"]}, early losses {a["lost_before_secured"]} → '
                                f'{b["lost_before_secured"]}. [Action-ranking test]({rule.relative_to(TRIALS)})']
                    aim=responding.parent/"aim-at-support"/path.name
                    if aim.is_file():
                        rr=read(aim)
                        a,b,c=(rr["arms"][k] for k in ("live","tap","hold"))
                        lines+=["",f'Of {rr["positions"]} {group} ground passes, the engine selected the named '
                                f'outlet {a["targeted_support"]} times with live aim, {b["targeted_support"]} '
                                f'after a one-tick aim toward support, and {c["targeted_support"]} when aim '
                                f'was held through the restart. [Physical contacts]({aim.relative_to(TRIALS)})']
                suffix="-archive" if group=="archived" else ""
                aim_study=parent/("full-matches-choose-restart-receiver"+suffix)
                clip=aim_study/"two-ground-pass-receivers.mp4"
                if clip.is_file():
                    lines+=["",f'[Watch both recipients play out from the same ground free kick]({clip.relative_to(TRIALS)}). '
                            'The first controlled touch is marked on each side.']
                paired_value=aim_study/"paired-receiver-value/results.json"
                if paired_value.is_file():
                    rr=read(paired_value)
                    lines+=["",f'The receiver decision changed the initial aim in {rr["changed"]} of {rr["matches"]} '
                            f'{group} matches. Each comparison starts at the last shared restart.']
                    rows=[["Time from request","Paired games","Usual → selected, moves advancing 8 m",
                           "Usual → selected, moves with a shot","Goals for","Goals against"],
                          ["---","---:","---:","---:","---:","---:"]]
                    for sec in ("3","12","30"):
                        a,b=(rr["arms"][k]["windows"][sec] for k in ("usual","selected"))
                        rows.append([sec+" s",a["eligible"],
                            *(f'{a.get(k,0)} → {b.get(k,0)}' for k in ("progressed_8m","shot_in_move","goals_for","goals_against"))])
                    lines+=["",*table(rows),"",f'[Paired receiver outcomes]({paired_value.relative_to(TRIALS)}).']
                    first_touch=paired_value.parent/"first-touch/results.json"
                    if first_touch.is_file():
                        receipt=read(first_touch)
                        a,b=(receipt["arms"][k] for k in ("usual","selected"))
                        lines+=["",f'Both passes reached a teammate in {receipt["both_reached"]} paired games. '
                               f'Median forward distance to reception was {a["median_forward_m"]:.1f} → '
                               f'{b["median_forward_m"]:.1f} m. Nearest opponent at receipt was '
                               f'{a["median_space_m"]:.1f} → {b["median_space_m"]:.1f} m. '
                               f'The receiver kept the ball while moving less than one metre over half a second '
                               f'{a["held"]} → {b["held"]} times. [First touches]({first_touch.relative_to(TRIALS)})']
                for opponent,filename in (("sprint player","against-sprint-player.json"),
                                          ("same ground-pass prompt without aiming advice","against-numbered-ground-pass.json")):
                    matchup=aim_study/filename
                    if matchup.is_file():
                        rr=read(matchup)
                        a,b=(rr["totals"][k] for k in ("current","challenger"))
                        lines+=["",f'The recipient prompt versus the {opponent} on {rr["matches"]} {group} games '
                                f'changed wins {a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → '
                                f'{b["clean_wins"]}, goals for {a["goals_for"]} → {b["goals_for"]}, and goals '
                                f'against {a["goals_against"]} → {b["goals_against"]}. [Full matches]({matchup.relative_to(TRIALS)})']
                actual=aim_study/"actual-receivers/results.json"
                if actual.is_file():
                    arms=read(actual)["arms"]
                    for label,v in arms.items():
                        lines+=["",f'On {v["requests"]} {group} restarts with {label}, {v["targeted_support"]} '
                                f'kicks targeted the named outlet and he was the first player to control '
                                f'{v["first_control_by_support"]} passes. [Physical recipients]({actual.relative_to(TRIALS)})']
                numbered=parent/("full-matches-responding-free-kicks"+suffix)/"against-sprint-player.json"
                if numbered.is_file():
                    r=read(numbered)
                    a,b=(r["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'The numbered ground-or-loft prompt in {r["matches"]} full {group} matches '
                            f'changed wins {a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → '
                            f'{b["clean_wins"]}, goals for {a["goals_for"]} → {b["goals_for"]} and goals '
                            f'against {a["goals_against"]} → {b["goals_against"]}. [Full matches]({numbered.relative_to(TRIALS)})']
                candidate=parent/("full-matches-driven-free-kicks"+("-archive" if group=="archived" else ""))
                level=parent/("full-matches-restart-while-scoreless"+suffix)/"against-sprint-player.json"
                if level.is_file():
                    rr=read(level)
                    a,b=(rr["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'Offering the three delivery types only at 0–0 changed wins {a["wins"]} → '
                            f'{b["wins"]}, clean wins {a["clean_wins"]} → {b["clean_wins"]}, goals for '
                            f'{a["goals_for"]} → {b["goals_for"]} and goals against {a["goals_against"]} → '
                            f'{b["goals_against"]} across all {rr["matches"]} {group} games. '
                            f'[Full matches and paired differences]({level.relative_to(TRIALS)})']
                pair=candidate/"against-sprint-player.json"
                if pair.is_file():
                    r=read(pair)
                    a,b=(r["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'Offering a driven pass on {r["matches"]} full {group} games changed wins '
                            f'{a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → {b["clean_wins"]}, '
                            f'goals for {a["goals_for"]} → {b["goals_for"]} and goals against '
                            f'{a["goals_against"]} → {b["goals_against"]}. [Paired matches]({pair.relative_to(TRIALS)})']
                physical=candidate/"observed-kicks/results.json"
                if physical.is_file():
                    r=read(physical)
                    for k,label in (("h","loft"),("l","driven pass"),("p","short pass")):
                        c=r["by_request"].get(k)
                        if c:
                            lines+=["",f'On {group} fixtures, {c["matching_physical_kick"]}/{c["requests"]} '
                                    f'{label} requests reached the ball as intended. Our side secured '
                                    f'{c["secured"]} of those restarts before opponent control. '
                                    f'[Receiver and outcome at contact]({physical.relative_to(TRIALS)})']
        losses=speed_study/"turnovers-before-the-first-goal/results.json"
        if losses.is_file():
            lines+=["","### Which turnovers led directly to the first goal against?","",
                    "A turnover begins when an opponent controls the ball after our team last held it in open play. "
                    "The attack ends when we regain control, play stops or a team scores. Every turnover before the "
                    "first goal against enters the denominator, including ones we recover immediately.",""]
            rows=[["Fixtures","Location of last own control","Turnovers","Led to an opponent shot","Led to first goal against"],
                  ["---","---","---:","---:","---:"]]
            for group,data in read(losses).items():
                lines += [f'{group.capitalize()} had {data["attributed_to_direct_turnovers"]} first goals on these '
                          f'attacks across {data["first_goals"]} games conceding.',""]
                for place in ("defensive third","own middle third","attacking half"):
                    r=data["groups"].get("last own control / "+place,{})
                    rows.append([group,place,r.get("turnovers",0),r.get("led_to_shot",0),r.get("led_to_first_goal",0)])
            lines+=table(rows)+["",f'[Loss location, first opponent control and last kick]({losses.relative_to(TRIALS)})']
            sustained=losses.parent/"secure-possession/results.json"
            if sustained.is_file():
                lines+=["","#### How long did we really have the ball?","",
                        "Rebuild each attack requiring both teams to hold the ball for the specified number of "
                        "consecutive observations. The origin is our last established control before their recovery.",""]
                rows=[["Fixtures","Control needed","Own-half turnovers","First goals from own half",
                       "First goals from attacking half","Other first goals"],["---","---:","---:","---:","---:","---:"]]
                for group,data in read(sustained).items():
                    for ticks,v in data["thresholds"].items():
                        turns,goals=v["turnovers"],v["first_goals"]
                        half=("own middle third","defensive third")
                        rows.append([group,f'{int(ticks)/10:.1f} s',sum(turns.get(z,0) for z in half),
                                     sum(goals.get(z,0) for z in half),goals.get("attacking half",0),
                                     goals.get("without a qualifying turnover",0)])
                    x=data["final_control_spells"]["own-half losses leading to first goal"]
                    lines+=[f'On {group} fixtures, the final uninterrupted spell for the player losing possession '
                           f'lasted at most two ticks in {x["at_most_two_ticks"]}/{x["count"]} own-half losses that '
                           f'led to the first concession. An opponent was within 1.5 m at the last control in '
                           f'{x["opponent_within_1_5m"]}/{x["count"]}.',""]
                lines+=table(rows)+["",f'[Threshold sensitivity and control spells]({sustained.relative_to(TRIALS)})']
            for group in ("public","archived"):
                path=losses.parent/"first-touch-speed"/(group+"-result.json")
                if path.is_file():
                    r=read(path)
                    a,b=(r["arms"][arm] for arm in ("usual","inkling"))
                    lines+=["",f'At {r["cases"]} first contested touches in {r["matches"]} {group} games, Inkling '
                            f'chose {b["changed"]} sprint releases. Losses before three ticks of control '
                            f'{a["lost_before_secured"]} → {b["lost_before_secured"]}, secure recoveries '
                            f'{a["secured"]} → {b["secured"]}, eight-second goals against {a["conceded"]} → '
                            f'{b["conceded"]}. [Paired first touches]({path.relative_to(TRIALS)})']
        keeper_reports = [(group,speed_study/"keeper-advance-cover"/(group+"-result.json")) for group in ("public","archived")]
        if any(p.is_file() for _,p in keeper_reports):
            lines += ["","### Does the outfielder cover behind an advancing keeper?","",
                      "The keeper is already running toward the carrier. Each replay begins before the first concession "
                      "and measures the next five seconds. Advance warnings are at least five seconds apart.",""]
            rows = [["Fixtures","Advances","First goals within warning / all first goals","Outfielder's input",
                     "Goals for","Goals against","Secure recoveries","Goals prevented / introduced"],
                    ["---","---:","---:","---","---:","---:","---:","---:"]]
            for group,path in keeper_reports:
                if not path.is_file():
                    continue
                r=read(path)
                for arm,label in (("usual","Usual"),("idle","Idle for one input"),("cover","One covering input"),
                                  ("four","Up to four covering inputs"),("inkling",f'Inkling ({r["choices_changed"]} changes)')):
                    v=r["arms"][arm]
                    rows.append([f'[{group}]({path.relative_to(TRIALS)})',r["advances"],
                                 f'{r["covered_first_goals"]} / {r["first_goals"]}',label,v["goals_for"],v["goals_against"],
                                 v["regains"],f'{v["prevented"]} / {v["introduced"]}'])
            lines += table(rows)
        if any(p.exists() for _,p in full_speed):
            lines+=["","In full matches Inkling chooses each input after slowing down.",""]
            rows=[["Fixtures","Changed matches","Wins","Clean wins","Goals for","Goals against"],["---","---:","---:","---:","---:","---:"]]
            for group,p in full_speed:
                if p.exists():
                    r=read(p)
                    a,b=(r["totals"][arm] for arm in ("current","challenger"))
                    rows.append([f'[{group}]({p.relative_to(TRIALS)})',r["changed_matches"],
                                 *[f'{a[k]} → {b[k]}' for k in ("wins","clean_wins","goals_for","goals_against")]])
            lines+=table(rows)
        receipts=speed_study/"receiving-under-pressure/results.json"
        if receipts.is_file():
            moves=receipts.parent/"passing-moves/results.json"
            if moves.is_file():
                lines+=["","### How many completed passes lead up to our goals?","",
                        "An open-play move starts at our first controlled touch and ends at opponent control, "
                        "a stoppage or a goal. Each completed pass requires a physical kick by @ and control by a "
                        "different teammate. Return combinations and wide lofts into the central box can also "
                        "appear in the numbered rows.",""]
                rows=[["Fixtures","Completed passes in the move","Moves","Goals","Goals per move"],
                      ["---","---","---:","---:","---:"]]
                for group,record in read(moves).items():
                    for tag in ("0","1","2","3+","return combination","wide loft to central box"):
                        c=record["counts"].get(tag,{})
                        n,g=c.get("moves",0),c.get("goals",0)
                        rows.append([group,tag,n,g,f'{g/n:.1%}' if n else "—"])
                lines+=table(rows)+["","The observation interval ends 5.5 seconds before full time. "
                                    "Longer passing moves have already survived earlier challenges, so these "
                                    f'rates do not predict the benefit of adding a pass. [Starting half and excluded goals]({moves.relative_to(TRIALS)})']
            lines+=["","### What happens after a teammate receives a pass?","",
                    "The first half-second measures the receiver's movement. For players who still hold the ball, "
                    "the following two seconds measure opponent control, a shot and five metres of controlled "
                    "progress. Pressure is the closest opponent's distance at the end of the first half-second.",""]
            rows=[["Fixtures","Nearest opponent","Receiver moved in first 0.5 s","Receipts","Lost possession",
                   "Advanced 5 m","Shot"],["---","---","---","---:","---:","---:","---:"]]
            for group,record in read(receipts).items():
                c=record["counts"]
                lines += [f'{group.capitalize()} had {c["completed"]} controlled receptions from {c["passes"]} '
                          f'evaluable open-play passes, including {c["progressive"]} receptions at least 5 m '
                          f'upfield. The receiver played the ball within half a second on '
                          f'{c["released_within_half_second"]} receptions.',""]
                for distance in ("opponent within 3 m","more than 3 m of space"):
                    for motion in ("moved less than 1 m","moved at least 1 m"):
                        v=record["by_situation"].get(distance+" / "+motion,{})
                        rows.append([group,distance,motion,v.get("receipts",0),v.get("lost",0),
                                     v.get("progressed_5m",0),v.get("shot",0)])
            lines += table(rows)+["",f'[Per-situation counts and definitions]({receipts.relative_to(TRIALS)})']
            for group in ("public","archived"):
                path=receipts.parent/"turn-or-ground-pass"/(group+"-result.json")
                if path.is_file():
                    r=read(path)
                    a,b=(r["arms"][arm] for arm in ("usual","inkling"))
                    lines+=["",f'On {r["positions"]} {group} pressured receptions with a distinct option, '
                            f'Inkling changed {b["changed"]} inputs in {r["matches_changed"]} matches. Two-second '
                            f'losses {a["loss"]} → {b["loss"]}, five-metre advances {a["advance"]} → {b["advance"]}, '
                            f'five-second goals for {a["goals_for"]} → {b["goals_for"]} and against '
                            f'{a["goals_against"]} → {b["goals_against"]}. [Paired turns and passes]({path.relative_to(TRIALS)})']
                matched=receipts.parent/"turn-or-ground-pass/similar-receipts"/(group+"-result.json")
                if matched.is_file():
                    r=read(matched)
                    a,b=(r["arms"][k] for k in ("geometry","paired_evidence"))
                    lines+=["",f'Adding outcomes from other public matches to the same options on {group} fixtures '
                            f'changed how often Inkling kept the ball on the {b["sensitive"]} decisions where a '
                            f'button mattered, {a["good"]} → {b["good"]}. Across all {r["positions"]} receptions, '
                            f'turnovers {a["loss"]} → {b["loss"]}, goals for {a["goals_for"]} → {b["goals_for"]}, '
                            f'goals against {a["goals_against"]} → {b["goals_against"]}. [Paired evidence prompt]({matched.relative_to(TRIALS)})']
        direct = parent / "full-matches-reassess-duel-speed/against-single-release.json"
        if direct.is_file():
            d = read(direct)
            a, b = (d["totals"][key] for key in ("current", "challenger"))
            lines += ["", f'In {d["changed_matches"]}/{d["matches"]} paired matches, the first difference '
                      "between these two sprint prompts was a request to resume sprint 0.6 seconds after the "
                      f'same release. Wins {a["wins"]} → {b["wins"]}, clean wins '
                      f'{a["clean_wins"]} → {b["clean_wins"]}, goals for {a["goals_for"]} → '
                      f'{b["goals_for"]}, goals against {a["goals_against"]} → {b["goals_against"]}. '
                      f'[Per-match verification]({direct.relative_to(TRIALS)})']
        review = parent/"full-matches-reassess-duel-speed/paired-clean-sheets/results.json"
        if review.is_file():
            result = read(review)
            c = result["clean_sheets"]
            lines += ["", f'Over {result["matches"]} paired fixtures the sprint candidate gained {c.get("gained",0)} '
                      f'clean sheets and lost {c.get("lost",0)}. It gained {result["clean_wins_gained"]} clean wins '
                      f'and lost {result["clean_wins_lost"]}. [First concessions in the changed fixtures]({review.relative_to(TRIALS)})']
            late = review.parent/"last-sprint-release/results.json"
            if late.is_file():
                r = read(late)
                a,b,idle = (r["counts"][k] for k in ("release","steer","idle"))
                lines += ["", f'In {a["cases"]}/{r["newly_conceding"]} new concessions the candidate released sprint '
                          f'in the final five seconds of the scoring attack. Replacing only the last release with the '
                          f'original steering button led to {b["conceded_by_8s"]}/{a["cases"]} concessions within eight seconds. '
                          f'An idle input led to {idle["conceded_by_8s"]}/{a["cases"]}. [Exact branches]({late.relative_to(TRIALS)})']
        followups = parent/"replay-actual-sprint-followups"
        for name in ("public","archived"):
            path = followups/(name+"-result.json")
            if path.is_file():
                r = read(path)
                a,b = r["original"],r["revised"]
                lines += ["", f'On {a["reviews"]} actual sprint reviews from {r["matches"]} {name} fixtures, '
                          'showing the change in gap and possession since release changed '
                          f'{r["changed"]} decisions. Five-second goals against {a["conceded"]} → {b["conceded"]}, '
                          f'secure regains {a["recovered"]} → {b["recovered"]}. [Paired inputs]({path.relative_to(TRIALS)})']
    return lines


def box_entry_defense():
    parent = TRIALS/"defender-trailing-ball-v1"
    source = parent/"first-control-in-our-box/results.json"
    if not source.is_file():
        return []
    group = read(source)["groups"]["all"]
    lines = ["", "## How did the ball enter our penalty area before the first concession?", "",
             f'Across {group["matches"]} complete incumbent matches, {group["first_concessions"]} had a first '
             f'concession. In {group["goals_without_controlled_box_entry"]} of those, the opponents had no recorded '
             'control in the box during the final uninterrupted attack. A touch by our team or a stoppage ends the attack. '
             f'[Attacks and match ticks]({source.relative_to(TRIALS)})', ""]
    rows = [["First opposing control in our box", "Attacks", "First concessions", "Central receipt cue in scoring attack",
             "Median time from entry to goal"], ["---","---:","---:","---:","---:"]]
    for name, e in group["entries"].items():
        delay = e["median_seconds_to_goal"]
        rows.append([name,e["entries"],e["first_concessions"],e["preceded_by_receipt_prompt"],
                     f"{delay:.2f} s" if delay is not None else "—"])
    lines += table(rows)
    coverage = source.with_name("alert-coverage.json")
    if coverage.exists():
        c = read(coverage)["stats"]
        lines += ["", f'Following the carrier’s visible movement warned on {c["warned_before_or_at_entry"]} of '
                  f'{c["carry_entry_concessions"]} scoring carries by the time the carrier entered, a median '
                  f'{c["median_seconds_before_goal"]:.1f} seconds before the goal. On '
                  f'{c["confirmed_carry_by_06s"]}/{c["offers"]} alerts with full follow-up, the same player '
                  f'controlled the ball inside the area within 0.6 seconds. [Coverage]({coverage.relative_to(TRIALS)})']
    lanes = source.with_name("shooting-lane-cover.json")
    if lanes.is_file():
        data = read(lanes)
        lines += ["", "### Who covered the shooting lane when the warning appeared?", "",
                  "An outfielder screens the carrier when they are within six metres and within two metres of "
                  "the direct line from the carrier to the goal centre, between the two. The half-second column "
                  "covers cases where the same runner still held the ball. Recoveries require three consecutive "
                  "ticks of our possession. The goal column ends at our first controlled touch or a stoppage, "
                  f'with a five-second limit. [Individual warnings]({lanes.relative_to(TRIALS)})', ""]
        rows = [["Initial cover", "Warnings", "Screened / same carrier at 0.5 s", "Recoveries by 5 s",
                 "First goals conceded on this attack"], ["---", "---:", "---:", "---:", "---:"]]
        for name in ("controlled defender", "teammate only", "no outfielder", "all"):
            if name in data["groups"]:
                g = data["groups"][name]
                rows.append([name, g["alerts"], f'{g["screened_half_second"]}/{g["same_carrier_half_second"]}',
                             g["regains"], g["conceded_on_attack"]])
        lines += table(rows)
    kicks = source.parent / "no-entry-kicks/results.json"
    if kicks.is_file():
        data = read(kicks)
        lines += ["", f'For the {data["matches"]} first concessions without recorded opposition control in the box, '
                  "the native touch log identifies the last deliberate pass, shot or header in the five seconds "
                  "before the goal. The ball location comes from the observation at the start of that input tick. "
                  f'[Contacts and later deflections]({kicks.relative_to(TRIALS)})', ""]
        lines += table([["Last deliberate kick", "Goals"], ["---", "---:"]] + sorted(data["counts"].items()))
        replays = kicks.parent / "our-last-passes/paired-ground-passes.json"
        if replays.is_file():
            lines += ["", "### What happened between requesting the backpass and hitting the ball?", "",
                      "These eight-second replays start at each untouched own goal from a short pass aimed at the keeper. "
                      "The native engine records the target when the kick leaves the foot. The match trace records "
                      f'the first player other than the passer to control it. [Inputs and contacts]({replays.relative_to(TRIALS)})', ""]
            rows = [["Passer", "Input", "Target at contact", "First other control", "Goals against"],
                    ["---", "---", "---:", "---", "---:"]]
            for event in read(replays)["records"]:
                for name in ("usual", "hold_initial_aim", "turn_then_pass", "wait"):
                    arm = event["arms"][name]
                    target = arm["physical"]
                    touch = arm["first_other_control"]
                    control = "None before stoppage or cutoff"
                    if touch:
                        team, shirt = touch["owner"]
                        control = f'{"Our" if team == 0 else "Their"} #{shirt} at {touch["step"]/10:.1f} s'
                    rows.append([f'#{event["passer"]}', name.replace("_", " "),
                                 f'#{target["release"]}' if target else "No short kick observed", control, arm["conceded"]])
            lines += table(rows)
            choices = replays.with_name("focal-hosted-choices.json")
            if choices.is_file():
                records = read(choices)
                changed = sum(row["choice"] != row["usual"] for row in records)
                lines += ["", f'With both options described before contact, Inkling changed its choice on '
                          f'{changed}/{len(records)} focal decisions. [Exact hosted observations and replies]({choices.relative_to(TRIALS)})']
            post_read = replays.parent/"show-the-posts/results.json"
            if post_read.is_file():
                reads = read(post_read)
                changed = sum(r["choice"]!=r["original_choice"] for r in reads)
                lines += ["", f'Adding where the pass would cross our goal line changed {changed}/{len(reads)} '
                          f'choices on the same positions. [Observed goal geometry and replies]({post_read.relative_to(TRIALS)})']
            outlets = replays.parent/"all-short-outlets/results.json"
            if outlets.is_file():
                lines += ["", "For outfield short-pass requests within 35 metres of our goal, compare the pre-kick forecast "
                          "with the native target at foot contact. The two coaching examples are excluded. "
                          f'[Requests, targets and next physical touches]({outlets.relative_to(TRIALS)})', ""]
                rows = [["Fixtures","Requests","Matched short kicks","Forecast correct / comparable targets",
                         "Correct keeper forecasts / keeper forecasts with known target","Keeper touched first / keeper targets","Untouched goals"],
                        ["---","---:","---:","---:","---:","---:","---:"]]
                for name,counts in read(outlets).items():
                    c = Counter(counts)
                    rows.append([name,c["requests"],c["physical_short_passes"],f'{c["correct"]}/{c["comparable"]}',
                                 f'{c["predicted_and_actual_keeper"]}/{c["predicted_keeper_with_known_target"]}',
                                 f'{c["keeper_received_first"]}/{c["actual_keeper"]}',c["untouched_goal"]])
                lines += table(rows)
            forecasts = outlets.parent/"forecast-at-each-input/with-abstentions/results.json"
            if forecasts.is_file():
                lines += ["","### When can we identify the receiver?","",
                          "Each row compares the same kicks at the button press and while the original passer is "
                          "still controlled. The final column includes every available forecast at the later tick. "
                          f'[Per-tick grades and keeper false alarms]({forecasts.relative_to(TRIALS)})',""]
                rows = [["Fixtures","Time after request","Receiver forecast","Paired kicks","Right at request → at update",
                         "Right in top two / available"],["---","---","---","---:","---:","---:"]]
                for group,r in read(forecasts).items():
                    for offset in ("0","2","4","6","contact"):
                        for key,c in r["stages"].get(offset,{}).items():
                            method={"geometry":"Held heading","with_input":"Current input","learned":"Fitted receiver model"}[key]
                            time = "Contact (hindsight)" if offset=="contact" else f'{int(offset)/10:g} s'
                            rows.append([group,time,method,c["paired"],f'{c["request_correct"]} → {c["current_correct"]}',
                                         f'{c["top_two"]}/{c["available"]}'])
                lines += table(rows)
                ablation = forecasts.parent/"heading-or-movement/results.json"
                if ablation.is_file():
                    for group,v in read(ablation).items():
                        c=v["groups"]["all"]
                        lines += ["",f'Across the same {c["kicks"]} {group} kicks, the initial forecast was '
                                  f'correct {c["request_correct"]} times. Using the new heading with the old '
                                  f'positions gave {c["new_heading_correct"]} correct, updating positions alone gave '
                                  f'{c["new_positions_correct"]}, and updating both gave {c["both_correct"]}. '
                                  f'[Forecast comparison on identical kicks]({ablation.relative_to(TRIALS)})']
                safety=forecasts.parent/"outlet-safety/results.json"
                if safety.is_file():
                    lines+=["","### Does an open passing lane predict a safe first touch?","",
                            "An open lane requires at least 1.5 m of projected clearance, 2 m at the receiver, "
                            "and an onside receiver. The table counts confirmed kicks, the next physical touch, "
                            "and controlled progress of at least 10 m before a loss in the five-second window. "
                            f'[Pass outcomes]({safety.relative_to(TRIALS)})',""]
                    rows=[["Fixtures","Time","Lane forecast","Passes","Teammate first","Opponent first","Advanced 10 m"],
                          ["---","---","---","---:","---:","---:","---:"]]
                    for group,r in read(safety).items():
                        for t,classes in r["first_touches"].items():
                            for key,counts in classes.items():
                                c=Counter(counts)
                                rows.append([group,f'{int(t)/10:g} s',key.replace("_"," "),c["kicks"],c["first_teammate"],
                                             c["first_opponent"],c["advanced"]])
                    lines+=table(rows)
                    risk=safety.parent/"interception-risk/results.json"
                    if risk.is_file():
                        lines+=["","At 0.2 s the interception model estimates which side will touch the pass next "
                                "when a different player touches it. Lower Brier scores indicate smaller probability "
                                "errors. An AUC of 0.5 is chance ordering. Public predictions leave the evaluated "
                                f'match out of the fit. [Frozen model comparison]({risk.relative_to(TRIALS)})',""]
                        rows=[["Fixtures","Kicks","Opponent first","Method","Brier","AUC"],["---","---:","---:","---","---:","---:"]]
                        for group,r in read(risk).items():
                            for key,c in r["scores"].items():
                                rows.append([group,r["kicks"],r["opponent_touched_first"],key.replace("_"," "),
                                             f'{c["brier"]:.3f}',f'{c["auc"]:.3f}'])
                        lines+=table(rows)
                        for group in ("public","archived"):
                            forks_path=risk.parent/"one-steering-input"/(group+"-result.json")
                            if forks_path.is_file():
                                r=read(forks_path)
                                a,b=r["normal"],r["inkling"]
                                lines+=["",f'In {r["matches"]} {group} matches, the lower-risk heading was offered '
                                        f'on {r["always_lower_estimate"]["changed"]}/{a["requests"]} requests. '
                                        f'Inkling took it {b["changed"]} times. Teammate first touches '
                                        f'{a["first_teammate"]} → {b["first_teammate"]}, opponent first touches '
                                        f'{a["first_opponent"]} → {b["first_opponent"]}, goals conceded in five seconds '
                                        f'{a["conceded"]} → {b["conceded"]}. [One-input native replays]({forks_path.relative_to(TRIALS)})']
                        holding=risk.parent/"one-steering-input/steer-through-contact/results.json"
                        if holding.is_file():
                            for group,arms in read(holding).items():
                                a,b=arms["alternate"],arms["hold_outfield"]
                                lines+=["",f'On the {group} opportunities, steering once changed the identified kick '
                                        f'target {a["different_target"]} times. Keeping that outfield heading on '
                                        f'subsequent steering inputs until contact changed it {b["different_target"]} '
                                        f'times. [Physical kick and next-touch records]({holding.relative_to(TRIALS)})']
            conditional=outlets.parent/"hold-the-requested-heading/results.json"
            if conditional.is_file():
                lines += ["","On the same executed kicks, compare the original controls with keeping the initial "
                          f'aim on steering inputs until contact. [Paired outcomes]({conditional.relative_to(TRIALS)})',""]
                rows=[["Fixtures","Comparable kicks","Correct receiver, usual → held","Correct keeper, usual → held",
                       "Keeper forecasts on comparable kicks"],["---","---:","---:","---:","---:"]]
                for group,r in read(conditional).items():
                    a,b=(Counter(r["arms"][k]) for k in ("usual","held"))
                    rows.append([group,a["paired_targets"],f'{a["paired_correct"]} → {b["paired_correct"]}',
                                 f'{a["paired_correct_keeper"]} → {b["paired_correct_keeper"]}',a["paired_keeper_forecasts"]])
                lines += table(rows)
            full_outlet = parent/"full-matches-keep-ground-outlet/scorecard.json"
            if full_outlet.is_file():
                r = read(full_outlet)
                a,b = (r["totals"][k] for k in ("current","challenger"))
                lines += ["", f'Across {r["matches"]} full public fixtures, coaching before a keeper pass or '
                          f'during its wind-up changed {r["changed_matches"]} matches. Wins {a["wins"]} → {b["wins"]}, '
                          f'clean wins {a["clean_wins"]} → {b["clean_wins"]}, goals for {a["goals_for"]} → '
                          f'{b["goals_for"]}, goals against {a["goals_against"]} → {b["goals_against"]}. '
                          f'[Full matches]({full_outlet.relative_to(TRIALS)})']
    early = source.parent/"loose-ball-shot-warning/attributed-kicks.json"
    if early.is_file():
        data = read(early)
        timing = data["median_seconds_before_contact"]
        lines += ["", f'On {data["loose_at_shot"]} of these goals, an opponent struck a shot or header while the '
                  f'ball was recorded as loose. A warning identified the shooter before contact on '
                  f'{data["named_before_contact"]} of them. '
                  + (f'The median lead on matching warnings was {timing:.1f} seconds. ' if timing is not None else "")
                  + f'[Physical contacts and warning times]({early.relative_to(TRIALS)})']
        counts = read(early.with_name("all-warnings.json"))["stats"]
        lines += ["", f'Across all 280 matches, the predicted shooter became the first player recorded in control '
                  f'within one second on {counts["predicted_controls_in_one_second"]}/{counts["full_second"]} warnings '
                  "with complete follow-up. An immediate kick can occur without recorded control."]
    loose = source.parent/"loose-ball-shot-warning/paired-defensive-actions/hosted-results.json"
    if loose.is_file():
        lines += ["", "### Can Inkling defend the projected first-time shot?", "",
                  "From the same loose ball, Inkling can choose the existing action, move to intercept, "
                  "cover the likely shot or switch. Each distinct button has a five-second native continuation. "
                  f'[Paired results]({loose.relative_to(TRIALS)})', ""]
        rows=[["Group","Warnings","Changed","Goals against, usual → Inkling","Prevented / introduced",
               "Secure regains, usual → Inkling"],["---","---:","---:","---:","---:","---:"]]
        for label,data in read(loose).items():
            a,b=data["original"],data["inkling"]
            rows.append([label,a["alerts"],b["changed"],f'{a["conceded"]} → {b["conceded"]}',
                         f'{b["saved"]} / {b["introduced"]}',f'{a["regains"]} → {b["regains"]}'])
        lines += table(rows)
    forks = source.parent / "paired-choices/results.json"
    if forks.is_file():
        experiment = read(forks)
        lines += ["", "### Which action changes the outcome from the same warning?", "",
                  "Every option starts from the identical position. Each new press lasts 0.4 seconds. "
                  "The remaining five-second input sequence follows the recorded match. Box time counts "
                  "opposing control inside the area up to our first touch or the next stoppage. "
                  f'[Native continuations]({forks.relative_to(TRIALS)})', ""]
        rows = [["Fixture group", "Warnings", "Defensive button", "First goals conceded", "Secure regains",
                 "Seconds of opposing box control"], ["---", "---:", "---", "---:", "---:", "---:"]]
        for label, block in experiment.items():
            for action, results in block["choices"].items():
                rows.append([label, block["events"], action.replace("_", " "), results["ga"], results["regains"],
                             f'{results["box_ticks"]/10:.1f}'])
        lines += table(rows)
        choices = forks.parent/"press-or-switch/results.json"
        if choices.is_file():
            lines += ["", "### Does Inkling recognize when to press and when to switch?", "",
                      "In the last two columns, one of those two buttons conceded during the five-second replay "
                      "and the other kept the goal safe. Each cell counts how often Inkling chose the safer button. "
                      f'[Frozen choices and outcomes]({choices.relative_to(TRIALS)})', ""]
            rows = [["Fixtures","Prompt","Situations","Goals against","Secure regains","Safer switch chosen","Safer press chosen"],
                    ["---","---","---:","---:","---:","---:","---:"]]
            for label, group in read(choices).items():
                for name,r in group.items():
                    sensitive = r["press_vs_switch"]
                    ratios = [f'{sensitive[k]["chose_safer_button"]}/{sensitive[k]["positions"]}' if k in sensitive else "—"
                              for k in ("switch","controlled_press")]
                    rows.append([label,name,r["cases"],f'{r["before"]} → {r["after"]}',
                                 f'{r["regains_before"]} → {r["regains_after"]}',*ratios])
            lines += table(rows)
            actual = choices.parent/"actual-handoffs/results.json"
            if actual.is_file():
                result = read(actual)["when_safer"]
                lines += ["", "Replaying these decisions also identifies the controlled defender immediately after "
                          f'the switch or press. [Verified shirts and possession]({actual.relative_to(TRIALS)})', ""]
                rows = [["Safer button","Situations","@ already nearest","Switch changed shirt",
                         "Switch selected pre-input nearest","Press held on next tick"],
                        ["---","---:","---:","---:","---:","---:"]]
                for name,r in result.items():
                    rows.append([name,r["cases"],r["originally_nearest"],r["changes_shirt"],r["selected_original_nearest"],
                                 r["press_held_next_tick"]])
                lines += table(rows)
            no_press = choices.parent/"switch-versus-idle/results.json"
            if no_press.is_file():
                idle = read(no_press)
                lines += ["", f'In the {idle["cases"]} public situations where switching protected the goal and pressing '
                          f'conceded, a single idle input also protected the goal {idle["idle_also_safe"]} times. '
                          f'The switch and idle produced identical five-second observation sequences in '
                          f'{idle["same_tape_outcome"]} cases. [Matched switch and idle controls]({no_press.relative_to(TRIALS)})']
            handoff = choices.parent/"who-covers-after-switching/results.json"
            if handoff.is_file():
                for group,r in read(handoff).items():
                    a,b = r["original"],r["choice"]
                    lines += ["", f'In {b["cases"]} {group} situations, the revised prompt describes who marks the '
                              f'runner after a switch and projects both defenders forward by 0.4 seconds. Compared with '
                              f'the original three-button prompt, goals against {a["after"]} → {b["after"]}, secure '
                              f'regains {a["regains_after"]} → {b["regains_after"]}. [Choices and safer buttons]({handoff.relative_to(TRIALS)})']
        selective=forks.parent/"handoff-trailing-marker"
        if (selective/"public-result.json").is_file():
            lines += ["","### Handing over a runner who has got past our closest defender","",
                      "The prompt offers a switch when the controlled outfielder is nearest to the runner and behind "
                      "him along the line to goal. The totals include every carry warning, including unchanged plays.",""]
            rows=[["Fixtures","Warnings","Offered / pressed switch","Goals against","Prevented / introduced","Secure regains",
                   "Five-second criteria met"],["---","---:","---:","---:","---:","---:","---"]]
            for group in ("public","archived"):
                path=selective/(group+"-result.json")
                if path.is_file():
                    r=read(path)
                    c=r["inkling"]
                    rows.append([f'[{group}]({path.relative_to(TRIALS)})',c["cases"],f'{r["offers"]} / {c["changed"]}',
                                 f'{c["before"]} → {c["after"]}',f'{c["saved"]} / {c["introduced"]}',
                                 f'{c["regains_before"]} → {c["regains_after"]}',"Yes" if c["passed"] else "No"])
            lines+=table(rows)
            for suffix in ("","-archive","-confirmation"):
                path=parent/("full-matches-handoff-trailing-marker"+suffix)/"scorecard.json"
                if path.is_file():
                    r=read(path)
                    a,b=(r["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'On {r["matches"]} {suffix.strip("-") or "public"} full fixtures, wins {a["wins"]} → '
                            f'{b["wins"]}, clean wins {a["clean_wins"]} → {b["clean_wins"]}, goals against '
                            f'{a["goals_against"]} → {b["goals_against"]}. [Full results]({path.relative_to(TRIALS)})']
            for group in ("public","archived"):
                path=parent/f"full-matches-handoff-trailing-marker/first-input-after-switching/{group}-result.json"
                if path.exists():
                    r=read(path)
                    lines+=["",f'The original switch stays fixed. On {r["verified_transfers"]} eligible {group} '
                            f'handovers, the next shirt and carrier were verified. A first pressure input actually '
                            f'engaged pressure on {r["pressure_inputs_verified"]}/{r["attempted_pressure_checks"]} '
                            f'checked inputs. [First input on the new shirt]({path.relative_to(TRIALS)})',""]
                    rows=[["First choice","Compared switches","Goals against in 5 s","Secure regains",
                           "Median time among regains (s)"],["---","---:","---:","---:","---:"]]
                    for arm,c in r["arms"].items():
                        rows.append([arm,c["cases"],c["conceded"],c["secure_regains"],
                                     c["median_seconds_among_regains"] if c["secure_regains"] else "—"])
                    lines+=table(rows)
            for suffix in ("","-archive"):
                path=parent/("full-matches-pressure-after-handover"+suffix)/"against-switch-only.json"
                if path.is_file():
                    r=read(path)
                    a,b=(r["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'In {r["matches"]} paired full matches, switch-only and post-switch pressure coaching '
                            f'earned {a["wins"]} and {b["wins"]} wins, including {a["clean_wins"]} and {b["clean_wins"]} '
                            f'clean wins. Goals for {a["goals_for"]} → {b["goals_for"]}, goals against '
                            f'{a["goals_against"]} → {b["goals_against"]}. The new shirt applied pressure on '
                            f'{r["actions"]["native_pressure_verified"]}/{r["actions"]["pressed_on_first_input"]} first pressure inputs. '
                            f'[Switch-only comparison and verified first actions]({path.relative_to(TRIALS)})']
            recovery=parent/"full-matches-pressure-after-handover/regain-after-live-handover/results.json"
            if recovery.is_file():
                r=read(recovery)
                a,b=(r["arms"][k] for k in ("usual","pressure"))
                lines+=["",f'On the first differing input in each of {r["affected"]} full matches, replaying each '
                        f"player's own subsequent decisions yielded {a['secure_regains']} → {b['secure_regains']} "
                        f'secure recoveries within five seconds. Counting a timeout as five seconds, the average wait '
                        f'was {a["average_wait_capped_at_5s"]:.2f} → {b["average_wait_capped_at_5s"]:.2f} s. '
                        f'[Observed recovery times]({recovery.relative_to(TRIALS)})']
            for label,file in (("Sprint reassessment alone","against-sprint-player.json"),
                               ("Post-switch pressure alone","against-pressure-player.json")):
                path=parent/"full-matches-sprint-and-post-switch-pressure"/file
                if path.is_file():
                    r=read(path)
                    a,b=(r["totals"][k] for k in ("current","challenger"))
                    lines+=["",f'{label} → combined player across {r["matches"]} public matches. Wins '
                            f'{a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → {b["clean_wins"]}, '
                            f'goals for {a["goals_for"]} → {b["goals_for"]}, goals against {a["goals_against"]} '
                            f'→ {b["goals_against"]}. [Matched fixtures]({path.relative_to(TRIALS)})']
    for label, policy in (("Public", "shadow-box-entry"), ("Separate archive", "shadow-box-entry-archive")):
        path = parent/("full-matches-"+policy)/"scorecard.json"
        if path.exists():
            r = read(path)
            a,b = (r["totals"][k] for k in ("current","challenger"))
            lines += ["",f'{label} full matches with the option to cover the runner. Wins {a["wins"]} → {b["wins"]}, '
                      f'clean wins {a["clean_wins"]} → {b["clean_wins"]}, goals for {a["goals_for"]} → {b["goals_for"]}, '
                      f'goals against {a["goals_against"]} → {b["goals_against"]}. [Scorecard]({path.relative_to(TRIALS)})']
    combined=parent/"full-matches-cover-and-reassess/against-sprint-player.json"
    if combined.is_file():
        r=read(combined)
        a,b=(r["totals"][k] for k in ("current","challenger"))
        lines+=["",f'On the same {r["matches"]} public matches, adding box coverage to the sprint prompt changed '
                f'wins {a["wins"]} → {b["wins"]}, clean wins {a["clean_wins"]} → {b["clean_wins"]}, '
                f'goals for {a["goals_for"]} → {b["goals_for"]}, and goals against {a["goals_against"]} → '
                f'{b["goals_against"]}. [Paired scores against the sprint player]({combined.relative_to(TRIALS)})']
    keeper = parent/"uncovered-keeper-runs/results.json"
    if keeper.exists():
        lines += ["","### Calling the keeper on an uncovered run","",
                  "Each eight-second comparison starts while an outfielder cannot reach the projected run "
                  "and the carrier has no clear square pass. The idle comparison consumes the same two input ticks "
                  f'as the keeper call and its release. [Native replays]({keeper.relative_to(TRIALS)})',""]
        rows = [["Fixtures","Runs","Keeper moved differently from idle","Goals against, usual / idle / rush",
                 "Goals prevented / introduced by rushing","Secure regains, usual / rush"],["---","---:","---:","---:","---:","---:"]]
        for name,r in read(keeper).items():
            a,i,b=(r["arms"][k] for k in ("usual","idle","rush"))
            rows.append([name,r["breakaways"],r["keeper_moved"],f'{a["conceded"]} / {i["conceded"]} / {b["conceded"]}',
                         f'{b["prevented"]} / {b["introduced"]}',f'{a["secure_regains"]} / {b["secure_regains"]}'])
        lines += table(rows)
    return lines


def main():
    lines=["# Hard evaluation scorecards","","Each arrow runs from incumbent to candidate on identical opponent seeds."]
    lines+=recent_full_match_results()
    lines+=box_footwork_results()
    lines+=pass_and_press_scorecard()
    fixed=[(p,read(p)) for p in sorted(TRIALS.glob("*/scorecard.json"))]
    quick=[(p,read(p)) for p in sorted(TRIALS.glob("*/quick.json"))]
    if fixed or quick:
        lines+=["","## Public development fixtures and fresh validation",""]+paired_table(fixed+quick)
    reviews = sorted(TRIALS.glob("*/review-*.json"))
    if reviews:
        lines += ["", "## Clean wins gained and lost on public fixtures", ""]
        rows = [["Review","Matches","Gained","Lost","Retained","Same-policy repeat"],
                ["---","---:","---:","---:","---:","---"]]
        for p in reviews:
            r = read(p)
            same = r.get("same_policy_repeat")
            name = f"[{p.parent.name} · {p.stem.removeprefix('review-')}]({p.relative_to(TRIALS)})"
            rows.append([name,r["matches"],*[r["clean_wins"][k] for k in ("gained","lost","retained")],
                         f"{same['identical_decisions']:,} identical decisions" if same else "—"])
        lines += table(rows)
    values = TRIALS/"finishing-action-values"
    if (values/"model-results.json").is_file() and (values/"advantage-results.json").is_file():
        probability = read(values/"model-results.json")
        advantage = read(values/"advantage-results.json")
        lines += ["", "## Does a finishing estimate pick the better button?", "",
                  "Each position has native outcomes for every offered button. The first group uses predictions "
                  "made with its match left out of training. The second group uses the frozen model from the first.", ""]
        rows = [["Decision rule","Group","Positions","Buttons changed","Goals for, usual → rule","Goals against, usual → rule"],
                ["---","---","---:","---:","---:","---:"]]
        for title,file,arm,groups in (("Scoring probability","model-results.json","value",probability),
                                      ("Gain over current button","advantage-results.json","candidate",advantage["reports"])):
            for phase in ("fit","validation"):
                if phase not in groups:
                    continue
                item=groups[phase]
                a,b=(item["totals"][k] for k in ("usual",arm))
                rows.append([f"[{title}](finishing-action-values/{file})",
                             "Leave one match out" if phase=="fit" else "Separate fixtures",item["positions"],item["changed"],
                             f"{a['goals_for']} → {b['goals_for']}",f"{a['goals_against']} → {b['goals_against']}"])
        lines += table(rows)
    matched_finishes = values / "matched-attacks/results.json"
    if matched_finishes.is_file():
        lines += ["", "### Showing outcomes from similar finishing positions", "",
                  "Inkling could switch its usual action when the alternative had scored at least two additional "
                  "goals across eight similar training matches. Each offered button has its own eight-second "
                  f'native continuation. [Outcomes]({matched_finishes.relative_to(TRIALS)})', ""]
        rows = [["Group", "Positions", "Alternatives offered", "Choices changed", "Goals, usual → Inkling",
                 "Teammate received, usual → Inkling"], ["---","---:","---:","---:","---:","---:"]]
        for name, g in read(matched_finishes)["groups"].items():
            a, b = (g["totals"][key] for key in ("original", "inkling"))
            rows.append([name, g["cases"], g["offered"], g["changed"], f'{a["goals_for"]} → {b["goals_for"]}',
                         f'{a["teammate_received_before_loss"]} → {b["teammate_received_before_loss"]}'])
        lines += table(rows)
    other=[]
    for p in sorted((TRIALS/"reports").glob("*.json")):
        report=read(p)
        if "stages" in report:
            other.append((p,report))
    if other:
        lines+=["","## Previously played paired studies","",
                "Treat each stage as a separate comparison. Some studies reuse the same incumbent fixtures.",""]+paired_table(other)
    archive=TRIALS/"reports/incumbent-reliability.json"
    if archive.exists():
        r=read(archive)
        lines+=["","## Independent reliability of the incumbent","",
                "The target is 20 wins with zero conceded in each block. [Verified fixtures](reports/incumbent-reliability.json)",""]
        rows=[["Block","Wins","Draws","Losses","Clean wins","Goals for","Goals against"],
              ["---","---:","---:","---:","---:","---:","---:"]]
        for i,b in enumerate(r["blocks"],1):
            rows.append([i,*[b[k] for k in ("wins","draws","losses","clean_wins","goals_for","goals_against")]])
        lines+=table(rows)
        lines+=["","Combined, "+clean_win_interval(r["blocks"])]
    replay=defaultdict(list)
    for p in sorted((TRIALS/"reports").glob("*.json")):
        report=read(p)
        if "tasks" in report and "pack_sha256" in report:
            replay[report["pack_sha256"]].append((p,report))
    ranking_rows = [["Prompt", "Outcome to prefer", "Positions with a difference", "Correct / comparable pairs", "Tied rankings"],
                    ["---", "---", "---:", "---:", "---:"]]
    names = {"goal_difference":"Higher goal difference", "lost_3s":"Keep the ball for three seconds",
             "teammate_received_before_loss":"A teammate receives before losing the ball",
             "stable_regain_5s":"Secure regain within five seconds", "stable_regain_by_8s":"Secure regain within eight seconds",
             "clean_outlet":"Secure outlet", "central_control":"A teammate controls centrally"}
    for group in replay.values():
        suite=group[0][1].get("suite","ordinary tactical comparisons")
        source=next(folder for folder in (PACK, REGRESSIONS, FINISHING, DANGER_PACK, *REGAIN_PACKS.values()) if (folder/"manifest.json").is_file()
                    and signature(folder/"manifest.json")==group[0][1]["pack_sha256"])
        cases,answers=pack(source)
        lines+=["","## "+suite.capitalize(),"",
                f"Each row scores one chosen button per situation using the archived {'five' if source==DANGER_PACK else 'eight'}-second continuation. "
                "The best-button count covers situations where the available buttons produced different goal differences. "
                "For the same-menu control, apply the prompt’s choices from other match seeds offering identical buttons "
                "to this position, weighting each donor match equally. The column compares actual and expected total "
                "goal difference over positions with a match.",""]
        rows=[["Prompt","Situation","Cases","Goals for","Goals against","Best button when it mattered","Both state reads correct",
               "Actual / same-menu goal difference (positions)","Tactical outcomes"],
              ["---","---","---:","---:","---:","---:","---:","---:","---"]]
        for p,r in group:
            scored=grade(cases,answers,r["picks"])
            if len(r.get("resolved_rankings", {})) == len(cases):
                for metrics in rank_action_pairs(cases, answers, r["resolved_rankings"]).values():
                    for name, counts in metrics.items():
                        correct = counts["correct"] + .5 * counts["tied"]
                        ranking_rows.append([f"[{p.stem}]({p.relative_to(TRIALS)})", names[name], counts["positions"],
                                             f'{correct:g}/{counts["pairs"]}' if counts["pairs"] else "—", counts["tied"]])
            for task,s in r["tasks"].items():
                v=s["candidate"]
                extra=", ".join(f"{val} {key.replace('_',' ')}" for key,val in v.items() if not key.startswith("goals_"))
                if "first_goal" in s:
                    extra += f', {s["first_goal"]["prevented"]} goals prevented, {s["first_goal"]["introduced"]} introduced'
                gd=scored["tasks"][task]["goal_difference"]
                sensitive=gd["decisions_with_different_returns"]
                best=f"{gd['candidate_best_on_sensitive_decisions']}/{sensitive}" if sensitive else "—"
                contrast=[q for q in scored["state_pairs"] if q["task"]==task]
                both=f"{sum(q['both_best'] for q in contrast)}/{len(contrast)}" if contrast else "—"
                control = scored["same_menu_control"][task]
                matched = control["matched_positions"]
                actual = control["goals_for"] - control["goals_against"]
                expected = control["other_seed_goals_for"] - control["other_seed_goals_against"]
                against_menu = f"{actual:+d} / {expected:+.1f} ({matched})" if matched else "—"
                rows.append([f"[{p.stem}]({p.relative_to(TRIALS)})",task,s["cases"],v["goals_for"],v["goals_against"],
                             best,both,against_menu,extra])
        lines+=table(rows)
    if len(ranking_rows) > 2:
        lines += ["", "## Does Inkling rank the better action higher?", "",
                  "Each pair compares two available buttons replayed from the same position. For goal difference, "
                  "count pairs whose goal differences differ. For a tactical outcome, count pairs with the same goals "
                  "for and against and different tactical outcomes. An exact model tie earns half credit. "
                  "The table includes prompts that recorded every button score at every position. Multiple pairs "
                  "can come from one position.", "", *table(ranking_rows)]
    lines += goalward_kicks()
    lines += receiver_defense()
    lines += regain_sequences()
    lines += decision_markdown(decision_results(),table)
    lines += first_goal_defense()
    lines += box_entry_defense()
    if (TRIALS / "event-replays-v1" / "RESULTS.md").is_file():
        lines += ["", "## Passing and defensive recovery after each decision", "",
                  "Compare actual pass releases, receiver movement, shooting-lane coverage, recovery time and shots "
                  "from the same native positions. [Event scorecard](event-replays-v1/RESULTS.md)"]
    dest=TRIALS/"RESULTS.md"
    dest.write_text("\n".join(lines)+"\n")
    print(dest)


if __name__=="__main__":
    main()
