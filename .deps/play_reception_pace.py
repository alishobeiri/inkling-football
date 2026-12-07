"""Prospectively compare the pace choice at crowded receptions on full, paired hard fixtures."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
import shutil

from audit_pre_receipt_motion import SOURCE
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from fit_crowded_regain_warning import LEDGER
from match_analysis import score_totals
from match_store import load_match, save
from passing_targets import held_key
from play_crowded_warning import read
from qualify_full_time_pass_value import play
from qualify_inkling import ROOT, file_hash
from reception_pace import SYSTEM

OUT = LEDGER/"speed-on-regaining-possession"


def prepare():
    base = SOURCE/"player"
    new = OUT/"player"
    new.mkdir(parents=True, exist_ok=True)
    features = read(base/"features.json")
    features["lead_contact"]["reception_pace"] = dict(system=SYSTEM)
    frozen_json(new/"features.json", features)
    for name in ("tactics.txt", "sampler-checkpoint.txt"):
        if not (new/name).exists():
            shutil.copyfile(base/name, new/name)
        assert file_hash(base/name) == file_hash(new/name)
    design = OUT/"design.json"
    if not design.exists():
        known = {int(p.stem[6:]) for p in (ROOT/"runs").rglob("match-*.json") if p.stem[6:].isdigit()}
        rng = Random("Hard holdout for carrying pace immediately after regaining possession")
        seeds = []
        while len(seeds) < 80:
            n = rng.randrange(1000000, 1900000000)
            if n not in known and n % 2 == len(seeds) % 2:
                known.add(n)
                seeds.append(n)
        groups = {group:[sorted(seeds[i:i+20]), sorted(seeds[i+20:i+40])]
                  for group, i in (("screen", 0), ("confirmation", 40))}
        frozen_json(design, dict(groups=groups, code=file_hash(ROOT/"reception_pace.py"),
            profiles=[file_hash(p/"features.json") for p in (base, new)],
            method="Two independent, previously unplayed forty-match hard sets with both kickoff sides balanced. At the first controlled own-half reception within three metres of a challenger, if already sprinting on the intended heading, show opponent position and space ahead. Inkling may keep moving at sprint or release sprint. If it releases and later requests acceleration within one second of the same possession, offer one further pace choice. All other actions come from the existing policy. For each set require no fewer wins, clean wins, or net goals and no additional concessions, plus either fewer concessions or more clean wins. Use the same final score criterion in both sets."))
    plan = read(design)
    assert plan["code"] == file_hash(ROOT/"reception_pace.py")
    assert plan["profiles"] == [file_hash(p/"features.json") for p in (base,new)]
    return base, new, plan["groups"]


def window(rows, i):
    initial = rows[i]["state"]
    carrier = initial["active"]
    result = dict(lost_at_home=False, teammate=False, loss_first_second=False)
    for j in range(i+1, min(i+51, len(rows))):
        s = rows[j]["state"]
        if s["score"] != initial["score"] or s["mode"] != "normal":
            break
        side,n = s["possession"]
        if side == 1:
            result["lost_at_home"] = s["ball"][0] < 0
            result["loss_first_second"] = j-i <= 10
            break
        if side == 0 and n != carrier:
            result["teammate"] = True
    return result


def compare(stage, batches):
    pairs = []
    uses = Counter()
    for j, seeds in enumerate(batches, 1):
        for seed in seeds:
            path = OUT/f"{stage}-{j}"
            games = {arm:load_match(path/arm/f"match-{seed}.json") for arm in ("current", "pace")}
            a,b = [g["decisions"]+[dict(state=g["final_state"])] for g in games.values()]
            first = None
            for i,row in enumerate(b[:-1]):
                tag = row.get("reception_pace")
                if first is None:
                    assert a[i]["state"] == row["state"]
                    if a[i]["reply"] != row["reply"]:
                        assert tag and tag["original"] == a[i]["reply"] and row["reply"] == "R"
                        first = dict(tick=i, current=window(a,i), pace=window(b,i))
                if tag:
                    assert row["reply"] in tag["options"]
                    uses[tag["phase"]] += 1
                    if row["reply"] != tag["original"]:
                        uses[row["action"]] += 1
                    if row["reply"] == "R":
                        after = b[i+1]["state"]
                        assert "sprint" not in after["sticky"]
                        if after["active"] == row["state"]["active"] and after["mode"] == "normal":
                            assert held_key(after) == tag["heading"]
                            uses["heading_verified"] += 1
            if first is None:
                assert games["current"]["score"] == games["pace"]["score"]
            pairs.append(dict(seed=seed, first=first, **{k:g["score"] for k,g in games.items()}))
    totals = {k:score_totals([p[k] for p in pairs]) for k in ("current","pace")}
    changed = [p["first"] for p in pairs if p["first"]]
    windows = {k:dict(sum((Counter(f[k]) for f in changed),Counter())) for k in totals}
    report = dict(totals=totals, decisions=uses, changed_matches=len(changed), first_change_windows=windows,
                  passed=bool(changed and qualifies(*totals.values())), pairs=pairs)
    frozen_json(OUT/(stage+".json"), report)
    print(stage,totals,uses,windows,report["passed"],flush=True)
    return report


def main():
    base,new,groups=prepare()
    results={}
    for group,batches in groups.items():
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(play,group,arm,profile,batches,OUT) for arm,profile in (("current",base),("pace",new))]
            for job in jobs:
                job.result()
        result=compare(group,batches)
        results[group]=result["totals"]
        if not result["passed"]:
            break
    promoted=group=="confirmation" and result["passed"]
    report=dict(promoted=promoted,results=results)
    frozen_json(OUT/"decision.json",report)
    chosen=read(LEDGER/"selection.json")
    assert LEDGER/chosen["player"] in (base,new)
    if promoted:
        chosen.update(player=str(new.relative_to(LEDGER)), prior_player=str(base.relative_to(LEDGER)),
                      feature_sha256=file_hash(new/"features.json"),selected="Choose pace on crowded own-half receptions",
                      reason="Passed the clean-win and goal-difference criteria on two independent groups of forty hard fixtures.",
                      paired_report=str((OUT/"decision.json").relative_to(LEDGER)))
    chosen["latest_reception_pace"]=str((OUT/"decision.json").relative_to(LEDGER))
    save(LEDGER/"selection.json",chosen)


if __name__=="__main__":
    main()
