# Inkling plays Google Research Football

Inkling 2 Mini controls one player at a time in 11v11 Google Research Football. It reads a text description of the pitch, including an ASCII minimap, and chooses a one-token action. The project uses recorded matches and replays of individual decisions to improve passing, finishing and defense.

## Gameplay

| Two five-pass goals · 0:28 | Three-pass goal · 0:13 |
| --- | --- |
| [![Preview of the five-pass give-and-go](media/previews/five-pass.gif)](media/inkling-five-pass-goals-trimmed.mp4) | [![Animated preview of the three-pass goal](media/previews/three-pass.gif)](media/inkling-three-pass-goal-astra-credit.mp4) |
| [Watch both goals with the passes numbered](media/inkling-five-pass-goals-trimmed.mp4) | [Watch #6 → #4 → #10 → #9 and the finish](media/inkling-three-pass-goal-astra-credit.mp4) |

For a longer look at how the agent plays between chances, [watch a match replay (5:01)](media/match-15152.mp4).

## Results

Across 320 held-out matches on Hard, the evaluated policy won 239 (74.7%), drew 58 and lost 23. It scored 742 goals, conceded 220 and won 135 matches with a clean sheet. [Held-out scorecard](runs/showcase/established-all-held-out.json)

## Value-function graphs

### What is a position worth on Hard?

The model estimates how many goals Inkling will score minus how many it will concede over the next 28 seconds. The top row shows its estimates. The bottom row shows what happened across 46,045 open-play positions from 320 held-out Hard matches. Both rows use net goals per 100 positions, and Inkling attacks to the right.

![Four pitch heatmaps comparing estimated and observed 28-second net goals for Inkling and opponent possession on Hard](runs/charts/hard-pitch-value-28s.png)

One place the model underestimated danger was the central cell second from Inkling’s goal. With the opponent in possession there, the model estimated **+2** net goals per 100 positions for Inkling. The observed value was **−10**. [Pitch-cell data](runs/charts/hard-pitch-value-28s.json)

### How does direction matter on Medium?

These maps group short passes and sprints by where Inkling had the ball and whether the directional input pointed toward, across or away from the center of the opposing goal. Darker cells show where Inkling scored more often in the next 10 seconds. Gray cells had fewer than 30 decisions or fewer than five distinct match seeds.

![Six Medium pitch heatmaps showing observed scoring probability after short passes and sprints in three directions](runs/action-goal-values/pass-sprint-directions.png)

<details>
<summary>See the Medium pitch map split by possession</summary>

This map shows the chance Inkling scores minus the chance it concedes in the next 10 seconds, in percentage points. The left panel covers positions where Inkling’s controlled player had the ball. The right panel covers opponent possession.

![Two Medium pitch heatmaps showing 10-second net goal probability by possession](runs/action-goal-values/field-value-heatmap.png)

</details>

## Explore the project

| Folder | Contents |
| --- | --- |
| [agent/](agent/) | Match loop, pitch context, inference, controls and tactics |
| [training/](training/) | Counterfactual teacher, action ranking and fine-tuning scripts |
| [evaluation/](evaluation/) and [tests/](tests/) | Match scoring, fixed tactical decisions and automated checks |
| [experiments/](experiments/) | Research scripts grouped by method and tactical topic |
| [analysis/](analysis/) and [replays/](replays/) | Match analysis, visualization and replay tools |
| [runs/](runs/) | Published evaluation fixtures, reports and selected policy data |
| [media/](media/) | Gameplay highlights and a longer match recording |

## Run the code

Use Python 3.11 on macOS or Linux. The [environment definition](environment.yml) lists the native build dependencies. The match loop also imports the Google Research Football Python package (`gfootball`) and `python-dotenv`. With these available in your environment, run from the checkout root:

```sh
python run.py agent/game/football_loop.py --help
python run.py evaluation/hard_replay_evals.py --help
python run.py -m unittest discover -q
```

The launcher builds an ignored `.work/` directory that recreates the paths used when the replays were recorded. The scripts read and write `runs/` in the checkout. Use absolute paths for inputs elsewhere. Some experiments need additional engine binaries, model weights or hosted checkpoints. See the [Hard evaluation guide](docs/HARD_EVALS.md) for the recorded evaluation procedure.
