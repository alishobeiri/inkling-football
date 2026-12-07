"""Separate the immediate goal outcome from the final score after redirecting a queued pass."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from finish_interrupted_clearance_matches import OUT as FULL, RECENT
from match_analysis import score_totals
from match_store import save
from test_interrupted_pass_aim import OUT,files


def combine_short(groups):
    counts={}
    for mode in ("usual","wide"):
        c=Counter()
        for s in groups:c.update(json.loads((OUT/(s+".json")).read_text())["counts"][mode])
        counts[mode]=dict(c)
    return counts


def main():
    groups=("current","archive_a","archive_b")
    cases={k:json.loads((FULL/(k+".json")).read_text())["events"] for k in groups}
    recent=cases["current"];earlier=cases["archive_a"]+cases["archive_b"]
    assert len({r["seed"] for r in recent+earlier})==len(recent+earlier)
    scores={}
    for name,rs in (("current",recent),("archive",earlier),("all",recent+earlier)):
        a,b=(score_totals([r[k] for r in rs]) for k in ("usual","wide"))
        x=np.asarray([r["wide"][1]-r["usual"][1] for r in rs])
        ran=np.random.default_rng(9701)
        diffs=x[ran.integers(len(rs),size=(12000,len(rs)))].mean(axis=1)
        scores[name]=dict(matches=len(rs),usual=a,wide=b,games_with_fewer_conceded=int((x<0).sum()),
            games_with_more_conceded=int((x>0).sum()),goals_against_delta_per_game=float(x.mean()),
            paired_95=np.quantile(diffs,[.025,.975]).round(3).tolist())
    cohorts={}
    for name,stages,rs in [("current",RECENT,recent),("earlier",("archive_a","archive_b"),earlier)]:
        corrected={r["seed"]:r for r in rs}
        paths={int(p.stem[6:]):p for stage in stages for p in files(stage)}
        expected={int(e["seed"]) for stage in stages for e in json.loads((OUT/(stage+"-positions.json")).read_text())}
        assert expected==set(corrected) and expected<=paths.keys()
        # Summary score lists are optional for earlier match archives, so read the recorded final score.
        originals=[];updated=[]
        for seed,p in sorted(paths.items()):
            record=json.loads(p.read_text());score=record["score"];assert record["finished"]
            originals.append(score)
            if seed in corrected:assert corrected[seed]["usual"]==score
            updated.append(corrected[seed]["wide"] if seed in corrected else score)
        cohorts[name]=dict(fixtures=len(paths),opportunity_in=len(corrected),usual=score_totals(originals),wide=score_totals(updated))
    d=dict(method="At the first eligible loose-ball decision per fixture, the same hosted model can turn up the touchline for up to eight further ticks. Continue with its original policy to full time. For the unconditional historical totals, fixtures without such a decision remain on the identical native trajectory by construction. Earlier fixtures use three older contexts at the same checkpoint. The current and earlier seeds are disjoint.",short_current=combine_short(RECENT),short_archived=combine_short(("archive_a","archive_b")),matched_full_games=scores,first_intervention_across_all_fixtures=cohorts,native_example=json.loads((OUT/"verified-focal-touches.json").read_text()),video="interrupted-pass-across-goal.mp4")
    save(OUT/"comparison.json",d)
    print("full time",scores,"cohorts",cohorts,flush=True)


if __name__=="__main__":main()
