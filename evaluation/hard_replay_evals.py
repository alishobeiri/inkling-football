"""A fixed development exam for action-selection prompts using paired native continuations."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean
import json
import sys

from hard_evals import ROOT,TRIALS,CACHE,read,check,signature,verified_game
from match_store import save
from phase_controls import prompt_keys
from sampling_protocol import BALANCED_SUFFIX,MENU_SUFFIX,displayed_keys,menu_orders,policy_id
from hard_finishing_evals import PACK as FINISHING, TASK as FINISHING_TASK
from hard_regain_replay_pack import PACKS as REGAIN_PACKS, TASK as REGAIN_TASK, turnover_counts
from hard_danger_receipt_pack import PACK as DANGER_PACK, TASK as DANGER_TASK

PACK=TRIALS/"replay-pack-v1"
REGRESSIONS=TRIALS/"replay-regressions-v1"
METRICS={
    "outlet under pressure": ("clean_outlet","own_half_loss_before_outlet"),
    "standing or sliding challenge": ("stable_regain_by_8s","own_half_free_kicks"),
    "covering a runner": ("stable_regain_by_8s","box_before_regain"),
    "crossing from the wing": ("central_control","teammate_receipt"),
    FINISHING_TASK: ("teammate_received_before_loss","opponents_gained_in_open_play"),
    REGAIN_TASK: ("lost_1s","lost_3s","secure_outlet_3s","controlled_exit_8s"),
    DANGER_TASK: ("stable_regain_5s",),
}

# Within an identical scoreboard, evaluate the tactical outcome for that drill.
RANKING_TARGETS = {
    "outlet under pressure": ("clean_outlet", 1),
    "standing or sliding challenge": ("stable_regain_by_8s", 1),
    "covering a runner": ("stable_regain_by_8s", 1),
    "crossing from the wing": ("central_control", 1),
    FINISHING_TASK: ("teammate_received_before_loss", 1),
    REGAIN_TASK: ("lost_3s", -1),
    DANGER_TASK: ("stable_regain_5s", 1),
}


def rank_action_pairs(cases, answers, rankings):
    """Compare token preferences with both simulated outcomes from the same state."""
    ids = {c["id"] for c in cases}
    check(len(cases) == len(ids) and ids == set(rankings) == set(answers), "Incomplete ranked exam")
    groups = {}
    for case in cases:
        task, ident = case["task"], case["id"]
        outcome = answers[ident]["outcomes"]
        scores = rankings[ident]["mean_logprobs"]
        buttons = case["buttons"]
        check(len(set(buttons)) == len(buttons) and set(scores) == set(outcome) == set(buttons)
              and all(isfinite(v) for v in scores.values()), f"Invalid button ranking for {ident}")
        field, sign = RANKING_TARGETS[task]
        counts = groups.setdefault(task, {metric:Counter() for metric in ("goal_difference", field)})
        observed = set()
        for a, b in combinations(buttons, 2):
            left, right = outcome[a], outcome[b]
            gf = left["goals_for"] - right["goals_for"]
            ga = left["goals_against"] - right["goals_against"]
            if gf != ga:
                metric, advantage = "goal_difference", gf - ga
            elif gf == ga == 0 and left[field] != right[field]:
                metric, advantage = field, sign * (left[field] - right[field])
            else:
                continue
            observed.add(metric)
            agreement = advantage * (scores[a] - scores[b])
            counts[metric].update(pairs=1, correct=int(agreement > 0), tied=int(agreement == 0))
        for metric in observed:
            counts[metric]["positions"] += 1
    return groups


def available_text(text,options,system):
    order=list(displayed_keys(text,prompt_keys(system)))
    start=text.index(order[0]+"=")
    displayed=text[start:].split(" | ")
    check(len(displayed)==len(order) and set(options)<=set(order),"Unexpected choice menu")
    return text[:start]+" | ".join(s for s in displayed if s.split("=",1)[0] in options)


def build(regressions=False):
    sys.path.insert(0,str(ROOT/".deps"))
    import test_turn_during_an_unreleased_pass as outlet
    import test_a_reachable_standing_or_sliding_challenge as tackle
    import test_central_runner_from_the_wing as wing
    import replay_defensive_changes_from_kickoff as defense
    from unranked_defender_options import SYSTEM as defend_system,briefs

    def wing_text(g,t):
        return next(x[3] for x in wing.cases(g) if x[0]==t)
    def defend_text(g,t):
        return briefs(g,t,g["decisions"][t]["unranked_defender_options"])[0]
    sources=[
        ("outlet under pressure",outlet.OUT,outlet.MATCHES,"screen",outlet.SYSTEM,lambda g,t:outlet.chance(g["decisions"],t)[2]),
        ("standing or sliding challenge",tackle.OUT,tackle.STUDY,"screen",tackle.SYSTEM,lambda g,t:tackle.offer(g,t)[2]),
        ("crossing from the wing",wing.OUT,wing.MATCHES,"screen",wing.SYSTEM,wing_text),
        ("covering a runner",defense.OUT,defense.STUDY,"screen-*",defend_system,defend_text),
    ]
    folder_out=REGRESSIONS if regressions else PACK
    folder_out.mkdir(exist_ok=True,parents=True)
    ordinary=pack()[0] if regressions else []
    per_task=8 if regressions else 12
    inputs=[]
    outcomes={}
    for label,replays,matches,group,system,text_at in sources:
        candidates=[]
        excluded={c["seed"] for c in ordinary if c["task"]==label}
        available=list(replays.glob(group+"/seed-*.json"))
        if regressions:
            available.extend(replays.glob(group.replace("screen","confirmation")+"/seed-*.json"))
        for p in available:
            for r in read(p)["records"]:
                if len(r["arms"])<2 or r["seed"] in excluded:
                    continue
                wins={(a["outcomes"]["goals_for"],a["outcomes"]["goals_against"]) for a in r["arms"].values()}
                tactic={tuple(a["outcomes"][k] for k in METRICS[label]) for a in r["arms"].values()}
                if regressions and len(wins)==len(tactic)==1:
                    continue
                key=f"{label}:{r['seed']}:{r['tick']}"
                candidates.append((int(regressions and len(wins)==1),sha256(key.encode()).hexdigest(),p,r))
        used=set()
        for _,h,p,r in sorted(candidates,key=lambda item:item[:2]):
            seed,t=r["seed"],r["tick"]
            if seed in used:
                continue
            phase=p.parent.name.split("-")[0]
            folder=next(matches.glob(f"{phase}-*/challenger/match-{seed}.json")).parent
            g=verified_game(folder,seed)
            check(all(len(v["buttons"])==80 and v["buttons"][0]==k and v["end"] for k,v in r["arms"].items()),
                  "Missing full deterministic continuation")
            usual=r["choices"]["usual"]
            check(r["arms"][usual]["buttons"]=="".join(row["reply"] for row in g["decisions"][t:t+80]),
                  "Replay does not match its source trajectory")
            case_id=h[:16]
            line=available_text(text_at(g,t),list(r["arms"]),system)
            inputs.append(dict(id=case_id,task=label,system=system,observation=line,
                               buttons=sorted(r["arms"]),seed=seed,tick=t))
            outcomes[case_id]=dict(usual=usual,source=str(p.relative_to(ROOT)),
                                   outcomes={k:v["outcomes"] for k,v in r["arms"].items()})
            used.add(seed)
            if len(used)==per_task:
                break
        check(len(used)==per_task,f"Missing distinct verified cases for {label}")
    check(len(outcomes)==len(inputs)==4*per_task,"Incomplete replay pack")
    for name,obj in (("situations",inputs),("outcomes",outcomes)):
        f=folder_out/(name+".json")
        if f.exists():
            check(read(f)==obj,f"Frozen replay pack changed in {f}")
        else:
            save(f,obj)
    save(folder_out/"manifest.json",{n:signature(folder_out/(n+".json")) for n in ("situations","outcomes")})


def pack(folder=PACK):
    manifest=read(folder/"manifest.json")
    check(all(signature(folder/(n+".json"))==manifest[n] for n in ("situations","outcomes")),"Replay pack changed")
    return read(folder/"situations.json"),read(folder/"outcomes.json")


def state_pairs(cases, answers, picks):
    """Match distinct fixtures with the same buttons and incompatible best native returns."""
    groups=defaultdict(list)
    best={}
    for c in cases:
        key=c["id"]
        values={k:v["goals_for"]-v["goals_against"] for k,v in answers[key]["outcomes"].items()}
        best[key]={k for k,v in values.items() if v==max(values.values())}
        groups[c["task"],tuple(sorted(c["buttons"]))].append(c)
    opportunities=[]
    for rows in groups.values():
        for a,b in combinations(sorted(rows,key=lambda r:r["id"]),2):
            left,right=a["id"],b["id"]
            if a.get("seed",left)!=b.get("seed",right) and best[left].isdisjoint(best[right]):
                order=sha256(f"{left}/{right}".encode()).hexdigest()
                opportunities.append((order,a["task"],left,right))
    used=set()
    result=[]
    for _,task,left,right in sorted(opportunities):
        if left in used or right in used:
            continue
        used.update((left,right))
        result.append(dict(task=task,cases=[left,right],best_buttons=[sorted(best[left]),sorted(best[right])],
                           different_choices=picks[left]!=picks[right],
                           both_best=picks[left] in best[left] and picks[right] in best[right],
                           usual_both_best=all(answers[k]["usual"] in best[k] for k in (left,right))))
    return result


def same_menu_control(cases, answers, picks):
    """Compare each pick with this prompt's native buttons from other match seeds."""
    groups = defaultdict(lambda: defaultdict(list))
    for case in cases:
        if "seed" in case:
            menu = (case["task"], tuple(sorted(case["buttons"])))
            groups[menu][case["seed"]].append(picks[case["id"]])
    totals = defaultdict(Counter)
    for case in cases:
        task, ident = case["task"], case["id"]
        counts = totals[task]
        counts["exam_positions"] += 1
        if "seed" not in case:
            continue
        menu = (task, tuple(sorted(case["buttons"])))
        donors = [buttons for seed, buttons in groups[menu].items() if seed != case["seed"]]
        if not donors:
            continue
        native = answers[ident]["outcomes"]
        chosen = native[picks[ident]]
        counts["matched_positions"] += 1
        for field in ("goals_for", "goals_against"):
            counts[field] += chosen[field]
            # Equal weight per donor match, then per occurrence within that match.
            counts["other_seed_" + field] += mean(mean(native[k][field] for k in buttons) for buttons in donors)
    return dict(totals)


def replace_observations(cases, updates):
    """Use a new view of the same state while preserving every replayable action."""
    check(set(updates)=={c["id"] for c in cases},"A replacement observation is required for every frozen case")
    result=[]
    for c in cases:
        text=updates[c["id"]]
        check(isinstance(text,str) and text.strip(),f"Missing observation for {c['id']}")
        controls=prompt_keys(c["system"])
        check(set(displayed_keys(text,controls))==set(c["buttons"]),f"Different action menu for {c['id']}")
        menu_orders(text,controls)
        result.append(dict(c,observation=text))
    return result


def grade(cases,answers,picks):
    ids={c["id"] for c in cases}
    check(len(ids)==len(cases) and ids==set(answers)==set(picks),"One decision is required for every frozen situation")
    groups=defaultdict(lambda:dict(cases=0,changes=0,goal_sensitive_cases=0,tactic_sensitive_cases=0,
                                   usual=Counter(),candidate=Counter(),goal_difference=Counter()))
    missed=[]
    for c in cases:
        label=c["task"];key=picks[c["id"]];r=answers[c["id"]]
        check(len(c["buttons"])==len(set(c["buttons"])) and set(r["outcomes"])==set(c["buttons"])
              and r["usual"] in c["buttons"], f"Displayed buttons differ from replayed actions for {c['id']}")
        check(key in c["buttons"] and key in r["outcomes"],f"Unreplayed button for {c['id']}")
        s=groups[label];s["cases"]+=1;s["changes"]+=key!=r["usual"]
        continuations=r["outcomes"].values()
        s["goal_sensitive_cases"]+=len({(v["goals_for"],v["goals_against"]) for v in continuations})>1
        s["tactic_sensitive_cases"]+=len({tuple(v[k] for k in METRICS[label]) for v in continuations})>1
        for arm,button in (("usual",r["usual"]),("candidate",key)):
            s[arm].update({k:r["outcomes"][button][k] for k in ("goals_for","goals_against",*METRICS[label])})
        if label==REGAIN_TASK:
            s.setdefault("turnover_3s",Counter()).update(turnover_counts(r["outcomes"],r["usual"],key))
        if label==DANGER_TASK:
            before, after = (r["outcomes"][k]["goals_against"] for k in (r["usual"],key))
            s.setdefault("first_goal",Counter()).update(prevented=before>after, introduced=after>before)
        values={btn:v["goals_for"]-v["goals_against"] for btn,v in r["outcomes"].items()}
        best=max(values.values())
        sensitive=len(set(values.values()))>1
        gd=s["goal_difference"]
        gd["decisions_with_different_returns"]+=sensitive
        gd["best_observed_total"]+=best
        gd["usual_shortfall"]+=best-values[r["usual"]]
        gd["candidate_shortfall"]+=best-values[key]
        gd["candidate_best_on_sensitive_decisions"]+=int(sensitive and values[key]==best)
        if values[key]<best:
            missed.append(dict(id=c["id"],task=label,picked=key,best_buttons=sorted(k for k,v in values.items() if v==best),
                               goal_difference_shortfall=best-values[key]))
    return dict(tasks=dict(groups),picks=picks,state_pairs=state_pairs(cases,answers,picks),
                same_menu_control=same_menu_control(cases,answers,picks),missed_goal_difference=sorted(
        missed,key=lambda r:(-r["goal_difference_shortfall"],r["id"])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    packs=p.add_mutually_exclusive_group()
    packs.add_argument("--regressions",action="store_true",help="Use different situations selected for measurable action effects")
    packs.add_argument("--finishing",action="store_true",help="Use ordinary finishing decisions from public Hard matches")
    packs.add_argument("--regain-set",choices=tuple(REGAIN_PACKS),help="Use verified first-touch decisions at 0–0")
    packs.add_argument("--danger-receipts",action="store_true",help="Use the five-second central reception replays")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("build",help="Freeze twelve measured comparisons per task")
    offline=sub.add_parser("score",help="Score an object mapping each situation ID to its chosen key")
    offline.add_argument("picks",type=Path)
    hosted=sub.add_parser("prompt",help="Run hosted Inkling on each public menu in both or all cyclic orders")
    hosted.add_argument("--checkpoint",required=True,type=Path)
    hosted.add_argument("--coaching",type=Path,help="Additional coaching appended to each task's system prompt")
    hosted.add_argument("--observations",type=Path,help="JSON mapping every case ID to an alternative view of its state")
    hosted.add_argument("--task",choices=tuple(METRICS),action="append",help="Apply additional coaching only to this task")
    hosted.add_argument("--on-disagreement",choices=("usual","mean-logprob"),default="usual",
                        help="Use the archived action or Inkling's highest mean token log probability across button orders")
    hosted.add_argument("--rank-every-menu",action="store_true",
                        help="Choose directly by mean token log probability across menu orders on every case")
    for s in (offline,hosted):
        s.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.command=="build":
        if a.danger_receipts:
            from hard_danger_receipt_pack import build as build_danger
            build_danger()
        elif a.regain_set:
            from hard_regain_replay_pack import build as build_regains
            build_regains(a.regain_set)
        elif a.finishing:
            sys.path.insert(0,str(ROOT/".deps"))
            from hard_finishing_evals import build as build_finishing
            build_finishing()
        else:
            build(a.regressions)
        return
    folder=REGAIN_PACKS[a.regain_set] if a.regain_set else FINISHING if a.finishing else REGRESSIONS if a.regressions else PACK
    if a.danger_receipts:
        folder=DANGER_PACK
    cases,answers=pack(folder)
    if a.command=="score":
        result=grade(cases,answers,read(a.picks))
    else:
        from evaluate_inkling import DecisionCache
        if a.observations:
            cases=replace_observations(cases,read(a.observations))
        checkpoint=a.checkpoint.read_text().strip()
        coaching=a.coaching.read_text().strip() if a.coaching else ""
        check(not a.task or coaching,"Specify coaching when selecting a task")
        tasks=sorted({c["task"] for c in cases})
        check(not a.task or set(a.task)<=set(tasks),"Requested task is absent from the selected pack")
        cache=DecisionCache(CACHE,"",checkpoint)
        def choose(c):
            system=c["system"]
            if coaching and (not a.task or c["task"] in a.task):
                system=system.removesuffix(MENU_SUFFIX)+"\n"+coaching+MENU_SUFFIX
            text=c["observation"]
            votes=[] if a.rank_every_menu else [cache.choose(order,system) for order in menu_orders(text,prompt_keys(system))]
            if votes and (len(set(votes))==1 or a.on_disagreement=="usual"):
                return c["id"],(votes,None)
            balanced=system.removesuffix(MENU_SUFFIX)+BALANCED_SUFFIX
            key=cache.choose(text,balanced)
            with cache.lock:
                row=cache.db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",
                                     (policy_id(cache.model,balanced),text)).fetchone()
            rec=json.loads(row[0])
            check(rec["key"]==key and set(rec["mean_logprobs"])==set(c["buttons"]), "Incomplete hosted token ranking")
            return c["id"],(votes,dict(key=key,mean_logprobs=rec["mean_logprobs"]))
        try:
            with ThreadPoolExecutor(4) as pool:
                choices=dict(pool.map(choose,cases))
        finally:
            cache.db.close()
        votes={k:first for k,(first,_) in choices.items()}
        resolved={k:scores for k,(_,scores) in choices.items() if scores}
        picks={k:resolved[k]["key"] if k in resolved else v[0] if len(set(v))==1 else answers[k]["usual"]
               for k,v in votes.items()}
        result=grade(cases,answers,picks)
        result.update(votes=votes,order_disagreements=sum(len(set(v))>1 for v in votes.values()),
                      on_disagreement=a.on_disagreement,resolved_rankings=resolved,
                      observation_sha256=signature(a.observations) if a.observations else None,
                      checkpoint=checkpoint,coaching=coaching,coached_tasks=(a.task or tasks) if coaching else [])
        if a.rank_every_menu:
            result.update(votes={},order_disagreements=None,on_disagreement=None,decision_rule="mean-logprob on every case")
        if len(resolved) == len(cases):
            result["action_rankings"] = rank_action_pairs(cases, answers, resolved)
    result["suite"]="finishing decisions" if a.finishing else "action-sensitive regressions" if a.regressions else "ordinary tactical comparisons"
    if a.regain_set:
        result["suite"]=f"first touches at 0–0 · {a.regain_set}"
    if a.danger_receipts:
        result["suite"]="defending central receptions"
    result["pack_sha256"]=signature(folder/"manifest.json")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    save(a.out,result)
    print(json.dumps(result["tasks"],indent=2))


if __name__=="__main__":
    main()
