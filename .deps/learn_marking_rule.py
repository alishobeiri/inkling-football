"""Estimate when a particular marking button improves the score from matched native transitions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import time

from branch_marking_assignments import OUT as BRANCH
from coach_marking_board import settings
from test_marking_assignments import OUT as PROJECT
from test_restart_flight import ROOT, CACHE, SOURCE, qualification, twenty_clean_wins, fixtures, config
from test_carry_pressure import improved
from evaluate_inkling import DecisionCache
from marking_board import briefing, fits
from match_analysis import score_totals
from match_store import load_match, save
from passing_reward import passing_stats

OUT=PROJECT/"learned-marking"
FIELDS={"help_gap":(3,5,7),"my_gap":(6,10,14),"ball_depth":(22,32,42),"ball_width":(10,18),
        "mark_gap":(4,8,12),"goal_side":(-2,3),"pass_length":(12,20),"runner_width":(9,16),"lane_gap":(4,8,12)}
ADVICE=("Earlier games compared the two displayed actions from identical states. Consult both goal totals. "
        "When the alternative conceded fewer goals without harming the attack, use it if the runner is still a threat.")


def records(group):
    while not (BRANCH/f"{group}.json").exists():
        time.sleep(3)
    return [dict(seed=d["seed"],**c) for path in sorted((BRANCH/group).glob("seed-*.json"))
            for d in [json.loads(path.read_text())] for c in d["records"]]


def summarize(rows,rule):
    a=Counter()
    for c in rows:
        if not fits(c["facts"],rule):
            continue
        b=c["keys"]["original"]
        alt=c["keys"].get(rule["mode"],b)
        if alt==b:
            continue
        a["examples"]+=1
        for field in ("ga","gf"):
            a["base_"+field]+=c["outcomes"][b][field]
            a["new_"+field]+=c["outcomes"][alt][field]
    return a


def learn(rows):
    groups=[rows,[c for c in rows if c["seed"]%2==0],[c for c in rows if c["seed"]%2==1]]
    options=[]
    for key,values in FIELDS.items():
        for threshold in values:
            for below in (True,False):
                for mode in ("mark","lane"):
                    rule=dict(field=key,threshold=threshold,below=below,mode=mode)
                    total,even,odd=[summarize(group,rule) for group in groups]
                    if (total["examples"]<60 or total["base_ga"]-total["new_ga"]<3 or total["new_gf"]<total["base_gf"]-1
                            or any(x["base_ga"]<x["new_ga"] for x in (even,odd))):
                        continue
                    options.append(dict(rule,**total))
    return max(options,key=lambda r:(r["base_ga"]-r["new_ga"],r["new_gf"]-r["base_gf"],r["examples"])) if options else None


def policy(rule):
    fs=settings("distances",ADVICE)
    fs["marking_board"]["rule"]=rule
    return fs


def reserved_comparison(rows,rule):
    folders=[PROJECT/"confirmation/original",SOURCE.parents[2]/"contested-regain/development/original"]
    fs=policy(rule)
    cache=DecisionCache(CACHE,fs["marking_board"]["system"],(SOURCE/"sampler-checkpoint.txt").read_text().strip())
    groups={}
    for c in rows:
        groups.setdefault(c["seed"],[]).append(c)
    examples=[]
    for seed,group in groups.items():
        path=next(d/f"match-{seed}.json" for d in folders if (d/f"match-{seed}.json").exists())
        g=load_match(path)
        g["features"]=fs
        for c in group:
            if not fits(c["facts"],rule):
                continue
            cue=briefing(g,c["tick"])
            if cue and all(k in c["outcomes"] for k in cue[1]) and c["keys"]["original"] in cue[1]:
                examples.append((c,cue))
    try:
        texts=sorted({cue[0] for c,cue in examples})
        with ThreadPoolExecutor(max_workers=6) as pool:
            actions=dict(zip(texts,pool.map(cache.choose,texts)))
    finally:
        cache.db.close()
    tally=Counter()
    for c,(txt,keys) in examples:
        b=c["keys"]["original"]
        k=actions[txt]
        assert k in keys
        tally.update(examples=1,changed=k!=b)
        for val in ("gf","ga","box"):
            tally["base_"+val]+=c["outcomes"][b][val]
            tally["new_"+val]+=c["outcomes"][k][val]
    return tally


def run_mode(name,seeds,fs):
    goals=[]
    passes=Counter()
    for game in fixtures(OUT/"matches"/name,fs,seeds):
        goals.append(game["score"])
        passes.update(passing_stats(game))
    return dict(**score_totals(goals),scores=goals,passing=passes)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env")
    OUT.mkdir(exist_ok=True)
    seeds=list(range(10933,10973))
    save(OUT/"design.json",dict(fields=FIELDS,full_match_seeds=seeds,
        fit="Use 112 earlier matches. Select a single field, split and marking option observed at least 60 times. "
        "Require at least three fewer conceded goals, neither seed-parity half conceding more, and at most one "
        "attacking goal lost. Include only the winner in the live context.",
        gate="On 60 independent replay fixtures require fewer concessions or extra attacking goals and no additional "
        "concessions, at most one goal scored lost, and actual use of the alternative. Then require the standard "
        "clean-win/defense gate against the parent on 40 fresh fixtures."))
    rule=learn(records("training")+records("training-extra"))
    save(OUT/"rule.json",rule)
    if rule is None:
        save(OUT/"decision.json",dict(stopped="training"))
        return
    result=reserved_comparison(records("reserved-extra"),rule)
    save(OUT/"held-out.json",result)
    print("rule",rule,"held out",result,flush=True)
    if not (result["changed"] and result["new_ga"]<=result["base_ga"] and result["new_gf"]>=result["base_gf"]-1
            and (result["new_ga"]<result["base_ga"] or result["new_gf"]>result["base_gf"])):
        save(OUT/"decision.json",dict(stopped="held out"))
        return
    arms={"original":config("meet"),"evidence":policy(rule)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={k:pool.submit(run_mode,k,seeds,fs) for k,fs in arms.items()}
        result={k:job.result() for k,job in jobs.items()}
    save(OUT/"matches.json",result)
    print({k:[r[n] for n in ("wins","clean_wins","goals_for","goals_against")] for k,r in result.items()},flush=True)
    if not improved(result["evidence"],result["original"]):
        save(OUT/"decision.json",dict(stopped="full matches"))
        return
    folder,r=qualification(OUT/"matches/evidence","medium")
    if r["passed"] and twenty_clean_wins(r["scores"]):
        qualification(folder,"hard")


if __name__=="__main__":
    main()
