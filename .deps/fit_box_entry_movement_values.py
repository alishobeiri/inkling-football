"""Learn the return of reaching the carrier or shooting lane from matched movement replays."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep

import numpy as np

from box_entry_read import SYSTEM, observation
from compare_clean_defenses import frozen_json
from compare_defender_moves_in_similar_games import grade
from evaluate_inkling import DecisionCache
from expand_defensive_footwork_training import OUT as MORE
from fit_paired_defensive_movement import action_features, fit
from hard_evals import CACHE, check, read, signature
from match_store import load_match, save
from qualify_inkling import ROOT
from replay_box_entry_choices import PARENT, fixtures
from replay_defensive_footwork_at_box_entry import OUT as NATIVE
from train_box_entry_footwork import BASE, wait_for


OUT = NATIVE/"movement-value-on-box-entries"
REWARD = np.array([1.,-1.5,.12,-.35])
MARGINS = (0.,.015,.04,.08)


def load_rows(paths,source,motion):
    rows = []
    for path in paths:
        pack = read(source/path.name)
        check(pack["source"]==signature(path),"Different movement replay")
        if not pack["events"]:
            continue
        game = load_match(path)
        game["features"] = dict(game["features"],defend_wide_delivery={"approach_model":motion})
        for e in pack["events"]:
            t = e["tick"]
            check(e["usual"]==game["decisions"][t]["reply"],"Wrong original input")
            x = {k:v for k in e["arms"] if (v:=action_features(game,t,k)) is not None}
            arms = {k:(v if "5s" in v else {"5s":v}) for k,v in e["arms"].items()}
            rows.append(dict(seed=pack["seed"],tick=t,usual=e["usual"],state=game["decisions"][t]["state"],x=x,arms=arms))
    return rows


def train(rows,horizon):
    seeds = sorted({r["seed"] for r in rows},key=lambda s:sha256(f"box movement folds {s}".encode()).digest())
    fold = {seed:i%4 for i,seed in enumerate(seeds)}
    data = []
    for r in rows:
        arms = {}
        for k,x in r["x"].items():
            if horizon not in r["arms"][k]:
                continue
            a = r["arms"][k][horizon]
            y = np.array([a["scored"],a["conceded"],a["regain"] is not None,a["penalty"] and not a["conceded"]],float)
            # All keys with the same modeled displacement share one vote within this position.
            group = tuple(x.round(7))
            arms.setdefault(group,[]).append(y)
        if len(arms)>1:
            opts = {i:(np.array(x),np.mean(ys,axis=0)) for i,(x,ys) in enumerate(arms.items())}
            data.append((r["seed"],r["tick"],r["usual"],opts))
    check(len({d[0] for d in data})>=16,"Insufficient independent movement training games")
    return np.array([fit([d for d in data if fold[d[0]]!=n])@REWARD for n in range(4)])


def propose(row, models):
    x,usual = row["x"],row["usual"]
    if usual not in x or len(x)<2:
        return
    # Each omitted quarter of training kickoffs and each measured horizon must support the gain.
    gains = [(float(np.min(models@(v-x[usual]))),k) for k,v in x.items() if k!=usual]
    return max(gains)


def choice_rows(rows,proposals,margin,cache=None,motion=None):
    def choose(pair):
        r,p = pair
        if p is None or p[0]<=margin:
            return r["usual"]
        if cache is None:
            return p[1]
        key = cache.choose(observation(r["state"],(p[1],r["usual"]),motion))
        check(key in (p[1],r["usual"]),"Unexpected defensive button")
        return key
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(choose,zip(rows,proposals,strict=True)))


def compare(rows,picks,horizon):
    a=grade(rows,[r["usual"] for r in rows],horizon)
    b=grade(rows,picks,horizon)
    passed = b["changed"]>=3 and b["ga"]<a["ga"] and b["gf"]>=a["gf"] and b["penalties"]<=a["penalties"]
    return dict(current=a,candidate=b,passed=passed)


def run(groups,expanded,motion):
    folder = OUT/("expanded" if expanded else "initial")
    folder.mkdir(exist_ok=True)
    extra = read(MORE/"games.json")
    def items(group):
        wait_for(group,groups[group])
        rows = load_rows(groups[group],NATIVE/group,motion)
        if expanded and group in ("train","tune"):
            while not (MORE/(group+"-result.json")).exists():
                sleep(4)
            rows += load_rows([ROOT/p for p in extra[group]],MORE/group,motion)
        return rows
    training = items("train")
    seeds = {r["seed"] for r in training}
    horizons = ("5s","12s") if expanded else ("5s",)
    models = np.stack([train(training,h) for h in horizons])
    tuning = items("tune")
    check(seeds.isdisjoint(r["seed"] for r in tuning),"Tuning seed appeared in training")
    proposals = [propose(r,models) for r in tuning]
    trials = []
    for margin in MARGINS:
        ks = choice_rows(tuning,proposals,margin)
        trials.append((margin,{h:compare(tuning,ks,h) for h in horizons}))
    def rank(v):
        margin,z = v
        b = z["5s"]["candidate"]
        return (all(a["passed"] for a in z.values()),-b["ga"],b["gf"],-b["penalties"],b["regains"],margin)
    margin,record = max(trials,key=rank)
    frozen_json(folder/"selection.json",dict(models=models.tolist(),training_matches=len(seeds),training_states=len(training),
                horizons=list(horizons),margin=margin,tuning=record))
    print(folder.name,"tune",record,flush=True)
    if not all(a["passed"] for a in record.values()):
        save(folder/"decision.json",dict(advance=False,stopped_at="tuning"))
        return
    cache = DecisionCache(CACHE,SYSTEM,(BASE/"sampler-checkpoint.txt").read_text().strip())
    both = True
    try:
        for group in ("public","archived"):
            rows = items(group)
            check(seeds.isdisjoint(r["seed"] for r in rows),"Held-out seed appeared in training")
            proposals = [propose(r,models) for r in rows]
            raw=choice_rows(rows,proposals,margin)
            answered=choice_rows(rows,proposals,margin,cache,motion)
            scores={k:compare(rows,v,"5s") for k,v in (("estimated",raw),("inkling",answered))}
            choices=[dict(seed=r["seed"],tick=r["tick"],usual=r["usual"],proposed=k,inkling=a)
                     for r,k,a in zip(rows,raw,answered,strict=True) if k!=r["usual"]]
            save(folder/(group+"-result.json"),dict(scores=scores,choices=choices))
            both &= scores["inkling"]["passed"]
            print(folder.name,group,scores,flush=True)
    finally:
        cache.db.close()
    save(folder/"decision.json",dict(advance=both))


def main():
    groups = fixtures()
    motion = read(PARENT/"players/current/features.json")["defend_wide_delivery"]["approach_model"]
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),geometry=signature(Path(action_features.__code__.co_filename)),
        bank=signature(NATIVE/"design.json"),expanded=signature(MORE/"design.json"),motion=motion,margins=list(MARGINS),
        method="Reuse the measured 0.6-second movement model and the existing nine-feature paired ridge fit. "
        "Fit changes in goals, regains and penalties only within each starting state. Give each modeled endpoint "
        "one vote regardless of equivalent keys. Require the proposed movement to beat the original in all four "
        "fits leaving out a quarter of training games. On expanded data require both five- and twelve-second "
        "models to favor the change. Choose the abstention margin on tuning games. Before a full match require "
        "the hosted two-move prompt to reduce goals against on both public and separate fixtures, preserve goals "
        "for and opposing penalties, and change at least three inputs. Report secure regains separately."))
    for expanded in (False,True):
        run(groups,expanded,motion)


if __name__=="__main__":
    main()
