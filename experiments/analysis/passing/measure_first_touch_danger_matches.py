"""Verify the independent hard fixtures and pool the identical first-touch policy over all sixty."""
import json

from match_store import save
from measure_hard_first_touch import pair,summarize
from test_first_touch_danger_matches import MODES,SEEDS,STUDY
from test_hard_first_touch import OUT


def main():
    for m in MODES:
        records=json.loads((STUDY/m/"verified-decisions.json").read_text())
        assert len(records)==len(SEEDS) and {r["seed"] for r in records}==set(SEEDS)
        assert all(r["verified_decisions"]==3001 for r in records)
    datasets={}
    reports={}
    for before,after in (("usual","touch"),("touch","stride"),("usual","stride")):
        tags=("hard_first_touch","first_touch_danger") if before=="usual" else ("first_touch_danger",)
        cases=[pair("",seed,root=STUDY,before_mode=before,after_mode=after,tags=tags) for seed in SEEDS]
        name=f"{before}_to_{after}"
        datasets[name]=cases;reports[name]=summarize(cases)
    prev=json.loads((OUT/"results.json").read_text())["matches"]
    recent=datasets["usual_to_touch"]
    assert not {p["seed"] for p in prev}&{p["seed"] for p in recent}
    totals=summarize(prev+recent)
    save(STUDY/"results.json",dict(comparisons=reports,fixtures=datasets,sixty_matches=totals))
    for name,report in [*reports.items(),("sixty",totals)]:
        print(name,report["stats"],report["paired"],flush=True)


if __name__=="__main__":
    main()
