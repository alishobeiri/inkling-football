# Evaluating Inkling on Hard

To use the archived shell commands below, run `python run.py --prepare` at the repository root, then `cd .work`. Commands that refer to local checkpoints, virtual environments or raw match archives require those inputs. File paths shown in plain code refer to the original research archive.

The target is a full 11v11 win with zero goals conceded, with Inkling choosing the single controlled player's actions. A 0–0 draw earns a clean sheet and zero clean wins. Keep goals scored and conceded visible separately so a low-scoring draw cannot pass as progress.

| Evaluation | Fixtures | What it decides |
| --- | --- | --- |
| Tactical replays | 48 fixed decisions, 12 per task | Which instructions are worth testing in matches |
| Tactical regressions | 32 further decisions, eight per task | Whether a change repeats known costly mistakes |
| First goal conceded | The first opposing shot that ended a clean sheet in each eligible development match | How long before contact a single input could still prevent that goal |
| Central opponent receptions | Every nonoverlapping qualifying change of opposing carrier while our clean sheet is intact | How often pressing or switching prevents a goal, introduces one, or wins the ball back |
| Carries into our penalty area | Every prospective carry warning in 280 verified Hard matches while our clean sheet is intact | Who covered the shooting lane, whether cover held for half a second and whether we recovered or conceded |
| First-time shots | Loose balls projected to reach an opponent near our goal | Whether the warning names the shooter before contact and whether changing direction or defender prevents a goal |
| Sprint after a defensive duel | Actual decisions 0.6 seconds after Inkling released sprint | Whether resuming sprint or steering changes a five-second regain or goal, and whether the same coaching improves full matches |
| Backpasses during the kick | Both untouched keeper-targeted short passes found among first concessions in the 280-game archive | Whether the direction used before foot contact changes the physical target, the actual receiver and the eight-second score |
| Finishing replays | One open-play chance from each of 40 public Hard fixtures | Whether shooting, carrying or passing creates a goal from the same position |
| Quick matches | 8 fixed Hard seeds, both players from kickoff | Whether a change affects play and which failures to inspect |
| Development | 40 fixed Hard seeds, including the quick eight | Whether to spend a new set of opponents on confirmation |
| Confirmation | 40 fresh Hard seeds, paired against the same incumbent | Whether a frozen candidate qualifies as an improvement |
| Reliability | Two further groups of 20 Hard seeds, candidate only | Whether it achieved 20 clean wins in each group |

## Iterating on coaching

Use the public situations to change one instruction at a time. In the outlet and crossing cases the question is whether a specific teammate actually receives the ball. In the close challenges and covering runs, the continuation measures regains, free kicks, box entries and goals. Each displayed button has an independently replayed eight-second continuation from the same native state. The original downstream player controls the rest of that continuation. A different full-match policy can take different follow-up actions.

The hosted scorer sends the observation and available buttons in each cyclic order. If Inkling disagrees across orders, the scorer falls back to the archived player's choice and records the disagreement. The evaluator keeps future outcomes in a separate file. The scorecard contains the actual button for every case. These are public development situations and they are deliberately balanced across tasks.

To test whether the fallback hides a better action, run the same prompt with `--on-disagreement mean-logprob`. On a split, this asks the hosted checkpoint for the probability of each legal one-token action in each menu position. It chooses the button with the highest mean log probability. The report records those scores and the original votes so both decision rules can be compared on identical native outcomes.

The ordinary pack uses a fixed hash ordering without consulting the scores to choose cases. The regression pack deliberately selects situations where the button changed a goal or the tactical outcome. Each task uses different match seeds across the two packs. Seventeen of the 32 regression decisions change the eight-second score. Use that pack to catch costly choices. Use full matches to estimate how often they matter.

```sh
.training/bin/python hard_replay_evals.py prompt \
  --checkpoint runs/hard-evals/outcome-counts-v1/players/challenger/sampler-checkpoint.txt \
  --coaching runs/hard-evals/replay-pack-v1/protect-the-next-touch.txt \
  --out runs/hard-evals/reports/my-coaching.json
```

Omit `--coaching` to score the existing instructions. To evaluate a custom context or ranking offline, read `situations.json`, choose one displayed button per case and pass the resulting JSON object to `hard_replay_evals.py score picks.json --out score.json`. Keys are case IDs and values are single button strings. The situation and outcome files live in `runs/hard-evals/replay-pack-v1`. The `build` command reproduces the pack from the archived native experiments and checks that existing cases agree.

Put `--regressions` before `prompt`, `score` or `build` to use the second pack. Put `--task 'outlet under pressure'` after `prompt` to localize new coaching to that task. All four tasks are scored each time.

Use `--finishing` for 40 attacking decisions eight to 26 metres from goal. Inkling sees the goalkeeper, the angle between the posts, the nearest defending outfielder, and the passing lane and expected receiver when a ground pass is offered. The 110 native alternatives change the eight-second goal difference in 12 of the 40 cases. Each scorecard counts how often Inkling chose a highest-return button on those sensitive decisions and lists each missed opportunity. The best observed return is an offline comparison using future play.

The state-reading check pairs positions from different match seeds that present exactly the same buttons. It requires the two positions to have disjoint sets of best buttons by observed eight-second goal difference. A fixed hash order selects pairs without reusing a position. To earn credit, the player must choose a highest-return button in both states. This catches policies that always shoot or always move in the same direction. The denominator shows how many such pairs the pack contains.

For example, in two positions #5 could shoot, pass to a likely #7, or carry diagonally. With the closest defender 1.8 m away, the short pass was the only action that led to a goal within eight seconds. With the defender 4.6 m away, the shot was the only action that did. The incumbent carried in the first situation and shot in the second, earning one correct decision and zero successful pairs. The case IDs are `finish-1707644494-710` and `finish-465411965-1935`. [Observations](../runs/hard-evals/finishing-pack-v1/situations.json) · [Native outcomes](../runs/hard-evals/finishing-pack-v1/outcomes.json)

```sh
.training/bin/python hard_replay_evals.py --finishing prompt \
  --checkpoint runs/hard-evals/outcome-counts-v1/players/current/sampler-checkpoint.txt \
  --coaching runs/hard-evals/finishing-pack-v1/look-at-the-keeper.txt \
  --out runs/hard-evals/reports/finishing-keeper-and-angle.json
```

## Comparing full policies

Give each candidate its own trial name. Player folders contain `tactics.txt`, `features.json` and `sampler-checkpoint.txt`. The runner freezes both players and the evaluation definition before playing. Use the same trial name to resume an interrupted run or expand the quick eight to the full forty.

```sh
.football/bin/python hard_evals.py run my-candidate \
  --current /path/to/incumbent/player \
  --challenger /path/to/candidate/player --until quick
.football/bin/python hard_evals.py run my-candidate
```

The second command continues through development, confirmation and reliability as far as the results allow. Each stage writes its scorecard before the next starts. A failed development or confirmation stops the trial. A new hypothesis gets a new trial and new confirmation and reliability seeds. Keep those seeds out of training and prompt selection.

A paired group passes when at least one native action changed, wins and clean wins held or increased, goals conceded held or decreased, and goal difference held or increased. It must also improve clean wins or reduce concessions. Apply the same rule independently in development and confirmation. Passing football guides the next coaching change. Only full-match results decide advancement.

The runner plays from kickoff through the normal hosted evaluation path. The verifier replays all 3,001 native states and checks the hosted choices. New proofs bind the match and settings files by hash. The scorecard checks identical starting states and all states up to the first different native action. Every paired result includes both trace paths and the frame of that first change.

## Reading the scorecard

Start with clean wins, wins, goals for and goals against. The report includes 95% bootstrap intervals for the paired difference, resampling whole opponent seeds. A small sample can leave the direction uncertain. Reusing development seeds makes changes comparable. Generalization is measured on the fresh stages.

For coaching, review the public matches that gained or lost a clean win. Each fixture includes the first different button, the first goal conceded by each player, and the last observed own-team control in the eight seconds before that goal. These timestamps locate the replay. Establishing whether an action caused the concession requires replaying alternatives from the same state.

```sh
.football/bin/python hard_eval_review.py runs/hard-evals/defender-trailing-ball-v1/quick.json \
  --repeat runs/hard-evals/outcome-counts-v1/quick.json \
  --out runs/hard-evals/defender-trailing-ball-v1/review-quick.json
```

The optional repeat compares two separately recorded incumbent runs on the same seeds, using the same cached hosted replies. It checks every logged decision, native observation and final state. A mismatch stops the review. Omit `--repeat` for a first run.

To evaluate a change to the observation itself, pass `--observations path/to/observations.json` to `hard_replay_evals.py prompt` with the appropriate pack flag. The JSON maps every frozen case ID to replacement text derived from what the player can observe at that tick. Each entry must retain the same set of labeled native buttons. For a finishing example, `runs/hard-evals/finishing-pack-v1/receivers-next-shot.json` adds the projected receiver's shooting angle, distance to goal and defensive obstruction alongside the ball carrier's. The scorer records the file hash.

| Diagnostic | Opportunity and outcome |
| --- | --- |
| Own-half build-out | Each controlled visit to our half. Count exits under our control and losses before exiting. |
| Pressured regain | Regain in our half with a rival within 4 m. Count a teammate holding the outlet for three consecutive observations within three seconds, and losses before the outlet. |
| Defensive transition | Opponent takes possession in our half after we last held it there. Count a stable recovery or a concession before recovery over eight seconds of open play. |
| Finishing | Controlled entry into the opponent's penalty area. Count goals in the next eight seconds before a restart or opponent possession. |
| Passing and crossing | Count progressive completions, advancing one-twos, central receipts and shot attempts from wide lofts. A pass request is an observed button press. |

Rates report numerator and denominator. A missing opportunity produces a null rate. Tactical windows of the same type do not overlap, and incomplete windows near full time are excluded. The two policies can create different numbers of opportunities. Compare totals alongside rates.

To score an existing paired study, run `hard_evals.py compare STUDY --out REPORT.json`. Add `--reference-root PATH` when a study shares its incumbent matches with another experiment. The command reads completed match traces and their prior native verification records. Run `.football/bin/python -m unittest test_hard_evals` to exercise the scoring rules.

Run `.football/bin/python hard_eval_report.py` to refresh the scorecards (`runs/hard-evals/RESULTS.md`) from trial results and reports.

## Event timing from native replay

Use the event scorecard (`runs/hard-evals/event-replays-v1/RESULTS.md`) to see what happened between the first button and the eight-second result. It covers 48 ordinary situations, 32 action-sensitive regressions and 40 finishing decisions. The player sees only the starting observation. Each offered button uses its recorded continuation, with the existing policy reacting to the resulting play. The native replay must reproduce every subsequent observation and physical contact twice.

For defending, score the original defender getting goal-side, covering the direct shooting lane, and closing to within 2 m. Track team recovery at two and eight seconds, and score an opponent shot before that recovery. The paired timing comparison separates shots prevented, shots introduced and time gained or lost when both choices allowed a shot.

For passing, track the actual kick, the engine-selected target when available, the first teammate to receive, a secure first touch, and whether the receiver moved or played the ball within half a second. Keep forward progress, our-half losses, offsides, shots and goals alongside those measures. Rates use the number of opportunities at each step.

```sh
env PYTHONPATH=.:.deps .football/bin/python hard_event_evals.py build
.football/bin/python hard_event_evals.py score runs/hard-evals/reports/finishing-receiver-shot-ranked.json \
  --out runs/hard-evals/event-replays-v1/finishing-receiver-shot-ranked.json
env PYTHONPATH=.:.deps .football/bin/python .deps/score_second_read_events.py
.football/bin/python hard_event_report.py
.football/bin/python -m unittest test_hard_evals test_hard_event_evals
```

Building the forks uses the local native contact observer and the match archives. With the native game already built, `env PYTHONPATH=.:.deps .football/bin/python .deps/build_referee_touch_observer.py --passes` builds the observer if needed. Once the forks are built, rescoring another hosted prompt on the same pack reads the recorded events locally. Use the fixed replays for coaching and the untouched full-match seeds to judge promotion.

The finishing scorecard also evaluates the context itself. It compares the predicted shirt with the engine target at contact and the teammate that actually received. For a correctly named receiver, it reports the arrival-time error from the original decision. Run `env PYTHONPATH=.:.deps .football/bin/python .deps/evaluate_receiver_forecasts_on_hard_finishes.py` after generating the event report to compare the displayed name with the frozen receiver model.

## From an own goal to a full-match test

The physical kick review (`runs/hard-evals/defender-trailing-ball-v1/conceded-goal-review/first-concession-kicks.json`) identifies the last kick and subsequent contacts before each first concession on the 40 public fixtures. The momentum test offers the original shot or loft and a turn upfield toward the nearer touchline. Inkling sees the running direction, distance to our goal and room to turn. The loft version also shows the keeper’s distance and the movement of the ball.

The action-value experiment (`runs/hard-evals/defender-trailing-ball-v1/goalward-exit-action-values/results.json`) measures what the alternative turn can achieve in the native engine. The hosted test scores both one-token choices in reversed menu orders and uses Inkling’s mean log probability if its answers split. Goal totals, possession time and the actual chosen buttons are recorded for both continuations.

The narrower running-line experiment (`runs/hard-evals/defender-trailing-ball-v1/goal-line-intersection-full-development/scorecard.json`) shows the menu when the player’s current velocity projects the ball between our posts. The turn remains Inkling’s choice. The ranking was selected from eight rules on 100 separate archived Hard fixtures. The complete-match study compares all 40 public seeds from kickoff to full time. Where the policy changes play, its native suffix must reproduce every observation on a second replay.

```sh
env PYTHONPATH=.:.deps .training/bin/python .deps/play_goal_line_intersection_context.py
env PYTHONPATH=.:.deps .football/bin/python .deps/qualify_goalward_kick_context.py --on-goal-line
```

The qualification command first cross-checks every native input against the ordinary hosted player on three public fixtures, including the two own goals. After a passing public result, the normal runner verifies the development fixtures and plays independent confirmation matches.

## How long does the defense have after a pass?

Run `env PYTHONPATH=.:.deps .football/bin/python hard_receiver_defense_evals.py` to replay the 40 public incumbent matches and score completed opponent passes into our defensive third. Set `--study PATH --arm challenger` to run it against a different frozen profile. Run `.football/bin/python hard_eval_report.py` to refresh the incumbent table.

For every reception the evaluator records the controlled and nearest outfield defender, their distances to the actual receiver and whether an outfielder covers the direct shooting lane. It takes those measurements both at the pass and at receipt. The receiver’s identity at pass time is a hindsight label for diagnosing the defense. It counts a shot when the receiver takes the next deliberate kick in the same possession, within eight seconds of the pass. It credits a goal if the score changes within a further 1.5 seconds before another deliberate kick. The last 9.5 seconds of each game are excluded to give every pass equal follow-up. Times are simulated seconds.

Use the per-match records to find a quick shot and replay an earlier mark or switch from the same state. The open-lane and covered-lane groups face different attackers and field positions, so comparing their raw rates measures an association.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/test_switch_during_opponent_pass.py` after building the reception records. On the first loose-ball observation immediately following the kick, fork the simulator for one decision and compare the usual button with one switch request. Both start with the same moving players. Read the actual controlled shirt on the next tick, record its distance to the eventual receiver and restore the original match. This isolates the effect of pressing switch on player selection. A separate continued replay is needed to measure whether a switch prevents a shot.

To test a live defensive prompt, run `env PYTHONPATH=.:.deps .training/bin/python .deps/evaluate_incoming_receiver_switch.py`. This evaluates every incoming-pass alert on two groups of 40 games, then offers up to three disjoint opportunities per game. The original button and a switch each get eight seconds of native play. Both prompt variants see the same situation and choose via the hosted checkpoint. Run `.deps/learn_interceptions_during_opponent_passes.py` with the football interpreter to fit the next-touch confidence, then `.deps/test_calibrated_receiver_warning.py` with the training interpreter to score the new wording on the same physical alternatives. Use the same `PYTHONPATH` for each command.

## Protecting a lead

The score-dependent defender uses the established two-order defensive prompt while ahead, during a clean sheet, when the controlled outfielder trails the ball. Both orderings must agree to change the usual action. At 0–0 the incumbent handles the decision. The full-match comparison (`runs/hard-evals/defender-trailing-ball-v1/full-matches-protect-lead/scorecard.json`) gives both scores for the 40 public Hard fixtures in aggregate.

```sh
env PYTHONPATH=.:.deps .training/bin/python .deps/play_defensive_context_through_full_time.py protect-lead
env PYTHONPATH=.:.deps .football/bin/python .deps/qualify_protecting_a_clean_lead.py
```

The qualification runner first reproduces all 3,001 decisions on four focal fixtures through the regular player entry point. It then verifies the full development comparison and continues the frozen player to fresh confirmation and reliability when the preceding stage passes.

## The first touch after a regain

Run the following to score the incumbent's public Hard games and 60 separate archived games. To score another frozen player, supply its trial using `--study` and choose `--arm challenger`. Omit `--archived` for a public-only comparison.

```sh
.football/bin/python hard_regain_evals.py --archived runs/hard-evals/defender-trailing-ball-v1/learned-goalward-exits/design.json
env PYTHONPATH=.:.deps OPENBLAS_NUM_THREADS=1 .training/bin/python .deps/test_scoreless_regain_first_action.py
.football/bin/python hard_eval_report.py
```

An opportunity starts on the first frame when the controlled player owns the ball in our half after an opponent owned it. Up to four simulated seconds of loose ball may connect the two touches. Restarts break the sequence. Each regain needs eight seconds of follow-up. Events from the same match can overlap and share a scoreline. The saved rows include the seed, tick, winner, first native action, score, and the timing of each outcome.

Score how often we lose the ball within one or three seconds, another teammate controls it for three consecutive ticks within three seconds, or our team carries or receives beyond halfway within eight seconds. Loss and secure outlet can both occur in one sequence. An opening goal is linked to a regain only when the opponent wins it back and scores within eight seconds of the regain, before another of our touches or a restart. The scorecard shows these sequences separately at 0–0, with a clean lead, and after conceding. Counts and match records (`runs/hard-evals/defender-trailing-ball-v1/regain-sequences/current/summary.json`)

The paired test uses the first eligible scoreless regain in each fixture. It requires pressure within four metres, a planned carry, and a projected onside outfield receiver on the current aim. Inkling sees space two metres along the carry, estimated pass-lane clearance, and the receiver's space. The two native buttons have independent eight-second continuations with the original player making subsequent decisions. Progress on this prompt requires fewer losses within three seconds, preserved secure outlets, controlled exits and goal totals, and at least five actual changes on each fixture set.

To check whether the carrier's current body motion and the tackler's approach change that decision, run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_scoreless_regain_pressure_read.py`. This uses the same buttons, hosted system prompt, fixture split and recorded native outcomes.

For immediate losses, run `env PYTHONPATH=.:.deps .football/bin/python .deps/replay_instant_regain_losses.py`. This diagnostic tries every enabled native button at the regain, 0.2 seconds earlier, and 0.4 seconds earlier. All later inputs are held fixed to isolate that one decision. Check how many losses could have been prevented at each timing and how many alternatives actually kept the ball for the next three ticks. These situations were selected because the recorded player lost the ball in one tick. They measure when the player can intervene. The paired carry-versus-pass test selects opportunities using the pitch state before the outcome is known.

Run `.deps/score_regain_approach_warning.py` and then `.deps/learn_regain_approach_warning.py` with the football interpreter and `PYTHONPATH=.:.deps` to test whether these moments can be recognized during play. Compare correct warnings, regains covered, and coverage of the one-tick losses. The learned cue uses 80 separate matches for fitting and 20 for selecting the cutoff before scoring the two diagnostic groups.

After the warning passes both groups, run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_outlet_before_predicted_regain.py`. This asks Inkling whether to prepare a ground pass before contact or continue its approach. Score the first eligible alert per fixture, including false alerts. Compare early regains, controlled ticks, secure outlets and the eight-second score from the same pitch state.

### Reuse the same decisions for a new prompt

The public pack has 26 carry-versus-pass decisions and the separate archived pack has 40. Each exposes the observation and buttons in `situations.json`. The answers and native outcomes live in a separate file. The score includes losses prevented and introduced, secure outlets, time to loss, controlled exits and goal totals. Within `turnover_3s`, `chosen_safe / sensitive` counts how often Inkling chose the safer first touch in positions where the two actions changed three-second possession.

```sh
.training/bin/python hard_replay_evals.py --regain-set public prompt --rank-every-menu \
  --checkpoint runs/hard-evals/defender-trailing-ball-v1/players/current/sampler-checkpoint.txt \
  --coaching my-tactics.txt --out runs/hard-evals/reports/my-first-touch.json
```

Use `--observations` to supply another view of each position, or `score picks.json --out score.json` to grade one recorded action per case. Switch to `--regain-set archived` to check a frozen change on the other group. The full-match confirmation and reliability stages use fresh seeds.

### Defending the first goal

The first test replays the opposing shots that ended a clean sheet on the 40 public Hard fixtures of the lead-protecting player. At 1.2, 0.8 and 0.4 seconds before contact, and at the shot itself, it compares each ordinary control, native pressure with the controlled player, and teammate pressure. When a verified pass reached the shooter, it also tests the first frame of possession. A goal counts as prevented if it stays out through two seconds after the original goal or the final whistle. The original inputs at every other step are fixed. These selected goals reveal how late an intervention could have worked.

The second test measures the cost of intervening during ordinary play. It triggers when control passes between two opponents while our clean sheet is intact and our controlled outfielder is defending. The ball must be within 25 m of the centre of goal and 15 m either side of centre. Restarts, our touches and gaps longer than four seconds break the transfer. An opportunity starts a five-second window and the next opportunity can start once that window ends. The event can qualify without a subsequent shot or goal.

From the same engine snapshot, the second test compares the usual action, one switch, a 0.4-second controlled press and a 0.4-second teammate press. For a press, the release consumes a second input four ticks later. Other inputs follow the original tape, including any movements. Each alternative must reproduce every observation on a second run. The scorecard counts goals prevented **and introduced**, splits by whether a defender screened the goal at receipt, and records when we secured three consecutive observations of possession. Use a full match with live decisions to evaluate the resulting coaching.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/trace_the_kick_before_first_concessions.py --study runs/hard-evals/protect-clean-lead-v1 --replay
env PYTHONPATH=.:.deps .football/bin/python .deps/replay_defense_before_the_scoring_kick.py
env PYTHONPATH=.:.deps .football/bin/python hard_danger_receipt_evals.py
.football/bin/python hard_eval_report.py
```

The central reception test also exports a reusable prompt exam. Once its native scorecard exists, build the pack and score the checkpoint. To run the shorter observation on exactly the same positions, add `--observations runs/hard-evals/protect-clean-lead-v1/danger-receipts/replay-pack/plain-observations.json` to the prompt command and choose a second output filename.

```sh
.football/bin/python hard_replay_evals.py --danger-receipts build
.training/bin/python hard_replay_evals.py --danger-receipts prompt --rank-every-menu \
  --checkpoint runs/hard-evals/protect-clean-lead-v1/players/challenger/sampler-checkpoint.txt \
  --out runs/hard-evals/reports/central-receipt-marking.json
```

The closer-teammate experiment uses this same trigger and offers a switch when another outfielder is at least two metres closer to the receiver. It repeats the comparison on 60 separate archived matches. The defensive scorecard (`runs/hard-evals/RESULTS.md`) reports both groups. Run `.deps/test_switch_when_teammate_is_closer.py` with the football interpreter for the native replays, then with the training interpreter and the `score` argument for the hosted decisions. Include `PYTHONPATH=.:.deps` for both commands.

### Grading action rankings

Use `--rank-every-menu` with any replay pack to record a token score for each available button. Refresh the scorecard (`runs/hard-evals/RESULTS.md`) with `.football/bin/python hard_eval_report.py`. Every pair of buttons with different simulated goal differences gives one comparison. At equal goals scored and conceded, a second comparison rewards the drill’s tactical objective, such as keeping possession for three seconds after a regain or reaching a teammate before an interception. Equal predicted scores earn half credit. The scorecard reports the number of distinct positions contributing pairs so a large menu remains distinguishable from several different attacks.

The same-menu control checks whether matching a choice to its particular state improved its return. For each position, take choices made by the same prompt in other matches that offered exactly the same native buttons. Score those choices using this position’s replay outcomes and average across donor matches. Compare that expectation with the actual pick over the same eligible positions. A constant-button policy has identical actual and control scores. Menus seen in only one match are excluded from both totals.

### From a defensive replay to a full match

The historical-outcomes experiment shows Inkling the number of goals prevented and introduced by an alternative in the eight most similar training matches, plus the number of recoveries gained and lost. The 80 training matches, 20 tuning matches, 40 public matches and 60 archived comparison matches have distinct seeds. Each training match contributes at most one position to an estimate. The public positions come from the lead-protection candidate and the 60 archived matches come from the incumbent. Both groups use the same frozen estimator.

Run the exact live prompt on those frozen positions, then compare it with the incumbent over complete Hard matches. The full-match prompt tells Inkling that it controls the release of a press. Each changed match records the exact native buttons, each subsequent choice to hold or release pressure, and the resulting pressure state. The five-second drill’s follow-up inputs come from the original match.

```sh
env PYTHONPATH=.:.deps .training/bin/python .deps/check_live_matched_receipt_prompt.py
env PYTHONPATH=.:.deps .training/bin/python .deps/play_defensive_context_through_full_time.py matched-receipt-advice
.football/bin/python hard_eval_report.py
```

To distinguish a poor sprint choice from an offer that arrived too late, run `env PYTHONPATH=.:.deps .football/bin/python .deps/score_speed_alert_timing.py`. It checks every clean-sheet period in the 40 public matches, then looks up the actual alert ticks in the timed native shot replays. The timing results (`runs/hard-evals/protect-clean-lead-v1/braking-on-the-actual-approach/alert-timing.json`) expose both alert volume and coverage of scoring shots.

### Defending a carry into our penalty area

Three questions use different denominators. Across all first concessions, classify how the opposition first controlled the ball inside our area on the scoring attack. Across all carry warnings, including false alarms, check whether the same carrier actually controlled the ball inside within 0.6 seconds. Across warnings with a full five seconds of follow-up, score the defensive response by who initially screened the shooting lane. The half-second cover rate uses only plays where the original runner still had the ball. Recoveries require three consecutive ticks of our possession. An opposing goal counts against the initial attack only until our next controlled touch or a restart.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/trace_first_control_in_our_box.py
env PYTHONPATH=.:.deps .football/bin/python .deps/measure_carry_alert_coverage.py
.football/bin/python hard_box_cover_evals.py
.football/bin/python hard_eval_report.py
```

The lane-cover results (`runs/hard-evals/defender-trailing-ball-v1/first-control-in-our-box/shooting-lane-cover.json`) identify the match, input tick, carrier and controlled defender for each warning. Initial cover describes the starting position. To compare actions from the same position, run `env PYTHONPATH=.:.deps .football/bin/python .deps/replay_box_entry_choices.py`. It replays the usual button, switching defender, pressing with either defender and moving goal-side, with the remaining inputs held fixed apart from releasing a new press. To check whether the context helps over a full game, run `env PYTHONPATH=.:.deps .training/bin/python .deps/play_defensive_context_through_full_time.py shadow-box-entry`.

Two training examples show why the defender assignment matters. In both, their #9 is 21.5 m from our goal line. The usual action conceded within five seconds.

| Starting position | Press with the controlled defender | Switch defender |
| --- | --- | --- |
| Our #6 is 2.1 m from #9. The closest other outfielder is 8.7 m away. Replay, tick 887 (`runs/hard-evals/defender-trailing-ball-v1/first-control-in-our-box/paired-choices/train/match-111163210.json`) | Recovered in 2.8 s | Protected the goal for five seconds without a secure recovery |
| Our #2 is 2.6 m from #9. Our #8 is 1.8 m away. Replay, tick 207 (`runs/hard-evals/defender-trailing-ball-v1/first-control-in-our-box/paired-choices/train/match-290793289.json`) | Conceded | Recovered in 2.2 s |

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_press_or_switch_on_carries.py` to compare two prompts, one showing these examples and one giving just the current positions and rules. The runner saves Inkling’s choices for every eligible warning on 40 public and 60 separate archived fixtures before grading either group. For cases where switching and pressing have different scoring outcomes, it also counts how often Inkling picked the safer button and how often its chosen action kept the clean sheet.

### First-time shots, defensive sprint and keeper backpasses

Run these commands from the project root, with `PYTHONPATH=.:.deps` in the environment.

| Question | Build native replays with `.football/bin/python` | Score the hosted decisions with `.training/bin/python` |
| --- | --- | --- |
| Can we see the shooter while the ball is still loose? | `.deps/measure_first_time_shot_warnings.py`, then `.deps/replay_the_defense_of_a_loose_ball.py` | `.deps/replay_the_defense_of_a_loose_ball.py score` |
| After slowing down, should this defender accelerate again? | `.deps/replay_the_sprint_followup.py` | `.deps/replay_the_sprint_followup.py score` |
| Will turning change who gets a pending short pass? | `.deps/trace_our_last_pass_before_a_concession.py`, then `.deps/replay_the_two_ground_passes_to_our_keeper.py` | `.deps/test_the_keeper_ground_outlet_read.py` |

The first-time-shot warning counts false alarms on ordinary play. The sprint test uses the actual follow-up decisions from the candidate's matches. The backpass drill deliberately starts at two own goals. Its full-match test also includes games in which keeper passes worked. Refresh the scorecards (`runs/hard-evals/RESULTS.md`) with `.football/bin/python hard_eval_report.py`.

To check the keeper forecast on ordinary play, run `.deps/grade_keeper_outlets_before_contact.py` with the football interpreter. It includes every eligible short-pass request before the first concession in two separate fixture groups, including passes projected to outfielders. The trace records the request, the confirmed kick, the target chosen at contact and the next physical touch. It also counts goals reached before anyone touched the pass.

For sprint changes, `.deps/review_clean_sheets_after_sprint_changes.py` pairs the 40 public fixtures by seed, then replays the first concession in games where one player kept a clean sheet and the other conceded. For press-or-switch choices, `.deps/verify_the_defender_selected_at_box_entry.py` verifies who actually controlled the next tick whenever the two actions had different scoring outcomes. `.deps/compare_switch_with_leaving_the_stick_alone.py` tests whether one idle tick also prevented the goals that switching prevented. Use the football interpreter for all three.

### Pass direction and defender handovers

The receiver drill starts with every eligible short pass requested by an outfielder within 35 metres of our goal while our clean sheet is intact. It reports how many requests produce an identifiable kick. Compare prediction accuracy at the request and two ticks later **on the same kicks**. The comparison that updates only the heading or only the positions shows how each input changes the forecast. The native replay that holds the initial direction changes the physical kick and records the target and first touch.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/grade_keeper_outlets_before_contact.py
env PYTHONPATH=.:.deps .football/bin/python .deps/check_receiver_forecasts_during_the_kick.py
env PYTHONPATH=.:.deps .football/bin/python .deps/separate_pass_direction_from_player_movement.py
env PYTHONPATH=.:.deps .football/bin/python .deps/check_if_holding_aim_delivers_the_predicted_pass.py
env PYTHONPATH=.:.deps .football/bin/python .deps/grade_the_safety_of_observed_outlets.py
env PYTHONPATH=.:.deps .football/bin/python .deps/fit_short_pass_interception_risk.py
```

If the arrival-time model improves both the Brier score and interception ranking on the separate fixtures, run `.deps/test_the_lower_risk_windup_direction.py` with the football interpreter, then the same script with the training interpreter and the `score` argument. The experiment changes one steering input 0.2 seconds after the pass request. It checks whether the ball actually gets to a teammate, and whether the change costs kicks or goals.

Run `.deps/check_contact_after_steering_toward_the_outlet.py` with the football interpreter to compare that single input with holding either heading until the physical kick.

The defender drill offers a switch when our closest outfielder is trailing the runner along the line to goal. It counts prevented and introduced goals separately, along with recoveries lasting at least three consecutive ticks. Its follow-up holds the switch fixed, verifies the shirt that took control, and tests the first button played by the new defender. Time to recovery is reported alongside the number of recoveries within five seconds. The match test measures wins, clean wins, and goals at both ends.

```sh
env PYTHONPATH=.:.deps .training/bin/python .deps/evaluate_the_trailing_marker_handoff.py
env PYTHONPATH=.:.deps .training/bin/python .deps/validate_the_handoff_on_full_time_results.py
env PYTHONPATH=.:.deps .football/bin/python .deps/grade_first_input_after_trailing_handoff.py
env PYTHONPATH=.:.deps .training/bin/python .deps/grade_first_input_after_trailing_handoff.py score
env PYTHONPATH=.:.deps .training/bin/python .deps/compare_pressure_after_the_same_switch.py
.football/bin/python hard_eval_report.py
```

### What still beats the sprint player?

The trajectory replay reconstructs every input and physical kick from 40 public and 60 separate archived full Hard matches. It checks the final state and score for each fixture. Fresh confirmation games stay outside these drills. The first-goal review links each first concession to the last deliberate kick and compares its shooter with shooters on ordinary attempts, including misses and saves. It also records how the attack entered the box and where our team last held the ball.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/trace_the_sprint_players_matches.py
env PYTHONPATH=.:.deps .football/bin/python .deps/locate_first_goals_against_the_sprint_player.py
```

Two interventions use those same matches. After a sprint release displaced a turn, Inkling chooses whether the same defender should finish that turn on the next tick. When the keeper is already moving toward the ball, the outfielder sees the distance to the carrier, the keeper's distance and the exposed shot lane. Inkling can cover that lane or keep its original input. Each drill replays both choices from the identical state and includes an idle control. The keeper drill also measures what happens if the defender sustains the run for up to four ticks.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/score_the_turn_after_releasing_sprint.py
env PYTHONPATH=.:.deps .training/bin/python .deps/score_the_turn_after_releasing_sprint.py score
env PYTHONPATH=.:.deps .football/bin/python .deps/grade_cover_behind_the_advancing_keeper.py
env PYTHONPATH=.:.deps .training/bin/python .deps/grade_cover_behind_the_advancing_keeper.py score
.football/bin/python hard_eval_report.py
```

The turn drill follows eight seconds after each evaluable release. The keeper drill uses five-second windows separated by a five-second cooldown and reports how many first goals fell outside them. Each experiment advances to full-match play only if Inkling chooses at least three different inputs, concedes fewer goals and preserves both goals scored and secure recoveries on each fixture set. A secure recovery requires three consecutive ticks of our possession.

The upfield-switch test starts from the exact attack in which #9 stayed in the attacking half after the ball bypassed him. It independently repeats the usual input, a switch and an idle input. After verifying the newly controlled shirt and its distance to the ball, it tests the same prompt on all 40 public matches. Both players make their own subsequent decisions. The comparison reports the other 39 matches separately.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/evaluate_the_upfield_switch.py verify
env PYTHONPATH=.:.deps .training/bin/python .deps/evaluate_the_upfield_switch.py
```

For attacking play, run `env PYTHONPATH=.:.deps .football/bin/python .deps/grade_movement_after_receiving_a_pass.py`. It starts from actual foot contact on every open-play pass by the controlled player. Once a teammate receives, the first half-second distinguishes a quick release from keeping the ball. Among players who still hold it, the next two seconds measure losses, progress and shots, grouped by movement, field half and nearest opponent. These frequencies describe observed play. A test from identical positions is needed to determine which button improves it.

After the full post-switch pressure comparison finishes, `env PYTHONPATH=.:.deps .football/bin/python .deps/measure_recovery_after_a_live_switch.py` follows each player's actual continuation from the first different input after the same switch. It counts secure recoveries by one, three and five seconds and includes unrecovered balls in the five-second capped wait. To test the same handover with the sprint player, run `env PYTHONPATH=.:.deps .training/bin/python .deps/compare_post_switch_pressure_on_the_sprint_player.py`.

To test how a receiver can escape pressure, run `.deps/replay_the_pressured_receivers_options.py` with the football interpreter and then with the training interpreter and the `score` argument, both with `PYTHONPATH=.:.deps`. Half a second after the same outfielder takes possession from a teammate, the prompt compares the usual run with a clearer turn and a short pass when the current aim offers an onside outlet. The drill measures two-second turnovers, progress and five-second goals from identical states.

For turnover cost by field position, run `env PYTHONPATH=.:.deps .football/bin/python .deps/measure_which_turnovers_cost_the_sprint_player.py`. It tracks every change from own to opposition control in open play while the clean sheet lasts. The resulting denominator lets you compare the danger of a loss in each zone. Each attack ends at our next controlled touch, a stoppage or a goal. The report includes attacks that began at restarts in its separate count of first goals outside this definition.

Then run `env PYTHONPATH=.:.deps .football/bin/python .deps/distinguish_a_contested_touch_from_a_turnover.py`. It rebuilds the complete possession sequence with one-, three- and five-tick control thresholds for both teams. This shows how often the attribution changes once a brief touch in a tackle is too short to establish possession.

Run `.deps/grade_the_contested_first_touch.py` with the football interpreter and then with the training interpreter and the `score` argument, both with `PYTHONPATH=.:.deps`. The comparison starts on the first recorded own touch with an opponent within two metres and sprint held. It scores the usual input, releasing sprint, and idle on losses before three consecutive own controls, secure recoveries and goals. It includes ordinary successful recoveries in both groups of fixtures.

### Who should pressure a clear run toward goal?

Use `.deps/evaluate_pressure_before_shooting_range.py` with the football interpreter and then with the training interpreter and the `score` argument, both with `PYTHONPATH=.:.deps`. The attacker must already possess the ball and be moving toward central shooting range, with every outfielder at least four metres away. Compare the usual action, an idle control, pressure from @ and pressure from a teammate. The replay verifies the pressure button, the release after 0.4 seconds and the native contact log. It counts shots before the first recovery or stoppage, and goals and secure regains over six seconds. The full-match version lets Inkling choose when to release the press.

To see whether the warning was available in time, run `env PYTHONPATH=.:.deps .football/bin/python .deps/grade_warnings_before_the_scoring_shot.py`. It counts each first scoring shot once and checks whether the pressure prompt appeared on the same attack before the kick. It also reports warnings that led to no shot.

Use the same two interpreters to run `.deps/evaluate_the_covering_run.py` and `.deps/evaluate_the_covering_run.py score` to test a covering run at the same warning. The option moves @ toward the lane between the runner's projected position and the goal, leaving another defender free to challenge. The replay verifies physical shots and checks whether @ reached the lane within 0.6 seconds.

### Can we keep possession from our own free kicks?

Run the following commands from the project root. The first examines all free kicks taken before the first concession, including successful deliveries. It identifies the intended receiver from the engine at actual kick contact. The second tests a ground pass, a lob and one idle input from the same initial state, when there is both a tightly marked teammate ahead and a nearby teammate with more space. It verifies which kick reached the engine and who the ball was aimed at. The scorer measures possession retained for half a second, early losses, goals scored and goals conceded over twelve seconds.

```sh
env PYTHONPATH=.:.deps .football/bin/python .deps/grade_free_kick_receivers.py
env PYTHONPATH=.:.deps .football/bin/python .deps/replay_the_ground_restart.py
env PYTHONPATH=.:.deps .training/bin/python .deps/replay_the_ground_restart.py score
.football/bin/python hard_eval_report.py
```

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/balance_the_free_kick_labels.py` to check whether the choice depends on the action token. It keeps the same observations and pass descriptions and asks Inkling twice, swapping the meaning of the one-token labels 1 and 2. Both assignments must agree on the ground pass for the live candidate to change its input.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/play_the_receiver_after_a_ground_free_kick.py` to play each ground pass forward with Inkling making the next 119 decisions from the ball and players it now sees. The original lob and the ground pass using the original follow-up inputs are the paired controls. The simulator verifies each state and physical kick on the altered path.

Run `python3 hard_restart_comparisons.py public` after those replays finish. The paired outcomes (`runs/hard-evals/defender-trailing-ball-v1/full-matches-reassess-duel-speed/free-kick-receivers/ground-or-lob/reacting-receiver/public-paired-outcomes.json`) count turnovers prevented and introduced, original scoring attacks preserved or lost, and new goals created within twelve seconds. Each comparison starts from the same position. The 95% intervals resample whole fixtures and express the change per 100 eligible restarts. Splits by score use information available before the kick. Splits by actual target explain the outcome after the kick. Use `archived` in place of `public` for the independent match collection.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/rank_the_two_reacting_restarts.py` to learn whether field position or marking gives a reason to change the delivery. It fits one threshold using the observed difference between paired ground and loft outcomes. Each public prediction excludes the match it predicts from training. The final rule is frozen on public games and scored against always-ground and always-loft on the archived collection. The hindsight ranking in the paired outcomes provides a ceiling for this two-action comparison.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/aim_the_ground_restart_at_support.py` to check whether a named teammate can actually be selected. It keeps the initial ground pass and compares live aim, one tick toward the nearby teammate, and aiming toward him throughout the taker's run-up. The primary measure is the shirt selected at actual contact. This is a control drill with replayed follow-up inputs.

During the run-up, the receiver-choice prompt shows the forward runner and the nearby teammate, clearance along each passing lane, the space each receiver is projected to have, and a possible next onside pass. Inkling decides whether to steer toward support at each input that would change. Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_the_named_receiver_in_full_matches.py` to compare the full games. The companion command `env PYTHONPATH=.:.deps .football/bin/python .deps/verify_the_named_restart_receiver.py` checks the actual kick target and the first shirt to control the ball.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/qualify_the_reacting_free_kick.py` to test the numbered pass prompt on full matches after its responsive replay qualifies. Both checks use the same public and archived fixtures as the incumbent. The full matches let the player choose every input from kickoff to full time.

The pre-kick receiver forecast in `.deps/predict_the_receiver_of_each_free_kick.py` grades the top shirt, the top two, and the forecasts with at least 60% estimated probability against the kick recorded by the engine. Its weights came from 80 older matches. Forecasts scored on fixed follow-up inputs describe the aiming behavior in those replays.

For the three-way match test, run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_the_driven_free_kick_in_full_matches.py`. The free-kick taker sees historical estimates for securing each delivery, advancing eight metres and losing the ball in our half. The additional choice is a driven long pass. The estimates come from earlier matches with disjoint seeds. Run `env PYTHONPATH=.:.deps .football/bin/python .deps/verify_the_driven_restart_at_contact.py` to measure the actual kick and target, and pair the first altered restart with the original sprint player.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_restart_choices_before_the_opening_goal.py` to offer the three deliveries only while the score is 0–0. The evaluator compares both players at full time on each seed and verifies that their first different button occurred at a scoreless free kick. The 40-match development result determines whether to run the separate 60.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_scoreless_restarts_on_the_incumbent.py` for the same free-kick choice on the retained player. This isolates the restart change from sprint coaching. The public 40, separate 60 and fresh 40 advance in order when the paired full-match scorecard passes.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/grade_the_first_touch_of_both_restart_receivers.py` to follow two ground passes played from the same free kick. The scorecard measures the territory gained before reception, space at the first touch, and whether the receiver releases, carries or holds the ball during the next half-second.

For loose balls, use `.deps/forecast_our_next_touch_before_switching.py` and then `.deps/estimate_whether_the_opponent_will_control_the_loose_ball.py` with the football interpreter and `PYTHONPATH=.:.deps`. They forecast the first controlled touch within two seconds under the original inputs. Run `.deps/choose_a_switch_with_a_next_touch_forecast.py` with the training interpreter to measure whether showing those forecasts to Inkling improves the choice to switch. The live comparison uses both players’ actual subsequent controls and scores eight-second regains and goals.

### How often does the choice actually matter?

The decision opportunity table (`runs/hard-evals/RESULTS.md#when-did-the-available-button-change-the-outcome`) compares every button Inkling saw in each scored position. It separates positions where the buttons produced the same tactical outcome from positions where Inkling could keep possession or prevent a shot by choosing differently. The scorecard shows the original player's choice, the new prompt's choice and the expected count for uniform random choice among the same buttons. A missed opportunity also checks the goals scored and conceded by the alternative.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/grade_evidence_for_the_receiver.py` to test whether adding paired outcomes from similar plays improves the pressured receiver's choice. Each example comes from a distinct public match. The current match is excluded, and the separate 60 matches supply evaluation outcomes only. Refresh the scorecard with `.football/bin/python hard_eval_report.py`.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/switch_for_a_loose_transition_ball.py` to test the same defender-switch prompt exclusively on loose balls travelling toward our goal. Its public comparison is exploratory. A qualifying change proceeds to the separate fixtures.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/measure_how_early_to_switch_on_a_loose_ball.py` to compare a switch on the first loose-ball warning with waiting three more inputs. Include transitions that disappear during the wait. The native replay checks who gained control, how long it took to win the ball, and goals for both sides over eight seconds.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_who_will_reach_the_loose_ball.py` to show Inkling how both teams are moving relative to the ball at the original switch time. Grade the choice against both live continuations from the same position. The scorecard also shows the choices on the larger sample with recorded follow-up inputs.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/confirm_the_loose_switch_against_the_sprint_player.py` for fresh confirmation. After both development comparisons qualify, the two frozen experimental players face the same 40 new Hard kickoffs. The report checks the first changed input and both final states.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/compare_the_first_change_of_pass_recipient.py` to measure what a different receiver did with the ball. For the first change of aim in each public match, the evaluator checks the actual target and recipient, eight metres of controlled progress, shots during the move and goals for either side within 3, 12 and 30 seconds. Each time window reports its own denominator. Both sides use the subsequent controls Inkling chose in the full match.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/score_pressing_when_the_challenge_is_reachable.py` to check whether the defender Inkling wants to send is close enough to make the challenge. Keep its press when that defender is the nearer of the two candidates at the carrier's projected position in 0.6 seconds and is within two metres. The scorecard checks opposing shots, regains and goals against from the same situations.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_the_reachable_press_in_full_matches.py` to test that choice and the timing of release in live matches. All 3,001 decisions of the verified sprint trajectory are checked for possible offers. A game with zero possible offers can reuse the identical trajectory. One such fixture is also rerun per cohort to verify that the inputs and final state match.

Run `env PYTHONPATH=.:.deps .training/bin/python .deps/test_the_new_pressure_release_in_full_matches.py` to change what Inkling sees when deciding whether to keep pressing. The same defender begins the same press. At each scheduled review, Inkling sees who has the ball now, where the original carrier was involved, and how far the ball has moved toward or away from goal. The evaluator verifies that the first different input came from that review and compares the durations of presses that were explicitly released.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/estimate_the_danger_of_an_opponent_shot.py` to compare the estimated probability of conceding from a physical shot using shot location, defender cover and goalkeeper position. The fit uses shots before the first concession on public Hard fixtures. It tests each public match with its shots excluded from training, then scores the frozen model on the separate 60 games.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/score_the_flight_of_an_opponent_shot.py` to estimate danger after seeing the first tick of ball flight. This observation can grade what a previous defensive action allowed. The scorecard reports how many shots were still observable, calibration against actual goals and error compared with assigning the same probability to every shot. The companion command `env PYTHONPATH=.:.deps .football/bin/python .deps/grade_the_shots_after_a_central_press.py` scores the physical shots after each defensive option in paired replays.

Run `env PYTHONPATH=.:.deps .football/bin/python .deps/rank_presses_from_similar_central_runs.py` to compare all three pressing choices in sixteen similar runs from separate public games. It checks whether the choice favored by those examples protects the clean sheet on the current play. The current match is excluded from the examples.

For the attacking side, run `env PYTHONPATH=.:.deps .football/bin/python .deps/measure_passing_moves_ending_in_a_goal.py`. Each open-play possession gets one completed-pass count, a starting half and an outcome. The report also counts quick return combinations and lofts received centrally in the box after a wide delivery. It reconciles its goal counts with the simulator score and records goals outside its observation window.

### What should the second defender do while a teammate presses?

The pass-lane experiment lets Inkling keep its movement or step into a reachable lane to an onside opponent. It shows the same two choices with reversed labels and requires agreement to change direction. The normal match runner archives both replies. Inspect a recorded decision with `player_context.py MATCH --decision N`. The normal-runner check (`runs/hard-evals/defender-trailing-ball-v1/full-matches-cover-pass-behind-presser/normal-match-runner/result.json`) compares every native input and the final state with the experimental match.

For an opposing carrier entering the box, the forecast scorecard (`runs/hard-evals/RESULTS.md#reading-the-shot-or-pass-at-the-edge-of-our-box`) compares physical shots and passes with what Inkling could predict. Run `.deps/replay_defensive_footwork_at_box_entry.py` with the football interpreter and `PYTHONPATH=.:.deps` to replay all eight movement directions and available defensive controls. Each branch changes one input, then follows the same five seconds of inputs. Run `.deps/train_box_entry_footwork.py` with the training interpreter to train the one-token Inkling specialist on those returns. Its evaluation compares the served checkpoint, the same prompt with the original weights, and the incumbent's action on independent matches.

To check whether Inkling copies a suggestion, `.deps/check_if_inkling_copies_the_defender_button.py` removes the sentence naming the incumbent action and measures the difference on the same native alternatives. To compare training objectives, `.deps/learn_box_entry_action_pairs.py` keeps the fixtures, reward and initial weights fixed and learns a preference between actions with different observed returns.

The expanded training bank in `.deps/expand_defensive_footwork_training.py` uses 200 additional historical Hard development fixtures. It verifies each match to the final whistle, samples up to two box entries per match without consulting the outcome, and measures each action at five and twelve seconds. The fixture manifest (`runs/hard-evals/defender-trailing-ball-v1/first-control-in-our-box/paired-choices/defensive-footwork/additional-development-games/games.json`) records the split before replay.

`.deps/compare_defender_moves_in_similar_games.py` compares movements in physically similar positions from two disjoint banks of training games. One bank proposes an alternative. The second estimates its five-second effect against the original action from the same positions. `.deps/show_defensive_replay_counts_to_inkling.py` keeps the two-button menu fixed and measures what changes when Inkling sees the concession and recovery counts.

`.deps/play_the_box_entry_comparison.py` runs the full-match movement comparison (`runs/hard-evals/compare-box-entry-movements-v1/experiment.json`). A model trained on previously recorded expert choices suggests a second movement. Inkling sees the movements, their projected distance from the carrier and the shooting lane, and chooses the button. Run with `env PYTHONPATH=.:.deps OPENBLAS_NUM_THREADS=1 .training/bin/python .deps/play_the_box_entry_comparison.py`. The ordinary runner records every choice and the verifier reproduces it in the native engine. `.deps/grade_the_box_entry_comparison.py` measures the same prompt on fixed five-second continuations.

For a full-match reward, run `.deps/learn_when_lane_covering_helps_the_full_match.py` with the training interpreter. Its experiment design (`runs/hard-evals/defender-trailing-ball-v1/full-matches-cover-pass-behind-presser/full-time-returns-on-other-seeds/design.json`) compares retaining the incumbent tactic with adopting the covering tactic from their first different decision. Both players choose subsequent inputs from their own observations. The experiment learns from paired final scores on 80 fixtures, chooses a threshold on 20 others, then compares the resulting strategy with each fixed tactic on the 40 and 60 development fixtures.

