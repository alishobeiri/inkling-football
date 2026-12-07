"""Show the two first-touch options and the goals, possession and cards observed on other kickoffs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist
from pathlib import Path
from time import sleep

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from evaluate_inkling import DecisionCache
from hard_evals import CACHE, check, read, signature, verified_game
from learn_the_first_touch_after_kickoff import OUT as BANK, choices, promising
from match_store import save
from passing_targets import held_key
from phase_controls import prompt_keys
from player_context import KEY_TO_ACTION
from replay_box_entry_choices import fixtures
from sampling_protocol import MENU_SUFFIX, displayed_keys
from short_pass_projection import projected, ranked_receivers
from shot_preparation import metres
from test_counterattack_outlet_context import cached_player


OUT=BANK/"hosted-first-touch"
SYSTEM=("You control @ at a centre restart. Attack right. Choose the first input that helps us score while "
        "protecting the clean sheet. Next tick you can react again. Movement and sprint stay held. A pass "
        "uses the heading at contact. A slide can concede a foul or card." + MENU_SUFFIX)


def menus(s,kind,original,alternative,plan,training):
    n=s["active"]
    side,owner=s["possession"]
    me,ball=metres(s["ours"][n]),metres(s["ball"])
    heading=held_key(s)
    teammates=[j for j,on in enumerate(s["ours_active"]) if j not in (0,n) and on]
    helper=min(teammates,key=lambda j:dist(metres(s["ours"][j]),ball),default=None)
    support="" if helper is None else f' Our supporting #{helper} is {dist(metres(s["ours"][helper]),ball):.1f} m from the ball.'
    text=(f'{kind.capitalize()}. Score {s["score"][0]}–{s["score"][1]}. '
          f'{"Our" if side==0 else "Their"} #{owner} has the ball. @ #{n} is {dist(me,ball):.1f} m away. '
          f'Our held direction is {heading or "none"}, sprint {"on" if "sprint" in s["sticky"] else "off"}.{support} ')
    if side==1:
        rival=metres(s["theirs"][owner])
        future=projected(s,"theirs",owner,3)
        end=projected(s,"ours",n,3)
        text+=(f'At current speed their next position in 0.3 s is {future[0]-rival[0]:+.1f} m right and '
               f'{future[1]-rival[1]:+.1f} m down from them, {dist(future,end):.1f} m from @. ')
    else:
        gap=min(dist(me,metres(p)) for p,on in zip(s["theirs"],s["theirs_active"]) if on)
        text+=f'The nearest opponent is {gap:.1f} m from @. '
    labels={}
    for key in (original,alternative):
        desc=KEY_TO_ACTION[key].replace("_"," ")
        if side==0 and heading and key in ("p","l"):
            targets=ranked_receivers(s,heading,5,9 if key=="p" else 23)
            if targets:
                desc+=f', likely toward #{targets[0][1]} if the heading stays held'
        labels[key]=desc
    ordered=sorted(labels)
    tail=" | ".join(f"{k}={labels[k]}" for k in ordered)
    sample=training[original]["cases"]
    plans={original:"The usual first move",alternative:{"short":"A short pass","carry":"A forward touch",
           "meet":"Moving to meet the projected touch","tackle":"Sliding when within 3 m and otherwise keeping the usual move"}[plan]}
    note=f"On {sample} training restarts of this type, both plans were followed by fresh decisions for 15 s. "
    for k in ordered:
        v=training[k]
        note+=(f'{plans[k]} (here {k}) scored {v["gf"]}, conceded {v["ga"]}, kept our team on the ball '
               f'{v["own_ticks"]/(10*sample):.1f} s on average and drew {v["yellow"]} yellow and {v["red"]} red cards for us. ')
    return text+tail,text+note+tail


def play(path,records,plan,training,cache):
    seed=int(path.stem[6:])
    game=verified_game(path.parent,seed)
    results=[]
    for r in records:
        check(r["seed"]==seed and r["source"]==signature(path),"Different kickoff source")
        arms=r["arms"]
        reference=arms["usual"]["key"]
        t=r["tick"]
        row=game["decisions"][t]
        k=plan.get(r["kind"])
        picks={"incumbent":"usual","without_counts":"usual","with_counts":"usual"}
        offered=False
        if k and arms[k]["key"]!=reference:
            alternative=arms[k]["key"]
            check(choices(row["state"],row["reply"])[k]==alternative and row["reply"]==reference,"Different kickoff buttons")
            lookup=training[r["kind"]]
            plain,expanded=menus(row["state"],r["kind"],reference,alternative,k,
                                 {reference:lookup["usual"],alternative:lookup[k]})
            for name,text in (("without_counts",plain),("with_counts",expanded)):
                check(set(displayed_keys(text,prompt_keys(SYSTEM)))=={reference,alternative},"Different hosted choices")
                reply=cache.choose(text)
                check(reply in (reference,alternative),"Unexpected kickoff decision")
                picks[name]=k if reply==alternative else "usual"
            offered=True
        results.append(dict(seed=seed,tick=t,kind=r["kind"],offered=offered,
            keys={name:arms[v]["key"] for name,v in picks.items()},outcomes={name:arms[v]["outcomes"] for name,v in picks.items()}))
    return results


def report(events):
    scores={name:Counter(cases=0,changed=0,gf=0,ga=0,own_ticks=0,attacking_third_ticks=0,yellow=0,red=0)
            for name in ("incumbent","without_counts","with_counts")}
    for r in events:
        for name,v in r["outcomes"].items():
            scores[name].update(cases=1,changed=int(r["keys"][name]!=r["keys"]["incumbent"]))
            scores[name].update({k:int(z) for k,z in v.items() if k!="first_secure_control"})
    a,b,c=scores.values()
    return dict(offers=sum(e["offered"] for e in events),scores=scores,
                changed_by_frequencies=sum(e["keys"]["with_counts"]!=e["keys"]["without_counts"] for e in events),
                passed=promising(c,a) and c["gf"]-c["ga"]>=b["gf"]-b["ga"])


def main():
    groups=fixtures()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),data=signature(BANK/"design.json"),system=SYSTEM,
        method="Use the restart types and alternatives selected on 80 training and 20 tuning matches. Compare "
        "the same two-input menu with and without the original training numbers. Inkling picks one button. "
        "Follow-ups in each verified branch use responsive incumbent Inkling decisions. Hold all other "
        "opportunities at the original input. Evaluate 40 public and 60 separate matches. Require the counts "
        "menu to gain paired utility in both, preserve goals scored, concessions and cards, and preserve goal "
        "difference versus the menu without counts before proceeding to full matches."))
    while not (BANK/"selection.json").exists():
        sleep(4)
    plan=read(BANK/"selection.json")["qualified"]
    if not plan:
        save(OUT/"decision.json",dict(advance=False,stopped_at="No option qualified on tuning"))
        return
    training=read(BANK/"train-result.json")["types"]
    passed=True
    for group in ("public","archived"):
        paths=groups[group]
        branch_cache=cached_player(paths[0].parent)
        cache=DecisionCache(CACHE,SYSTEM,(paths[0].parent/"sampler-checkpoint.txt").read_text().strip())
        try:
            collect(paths,group,branch_cache,BANK,str(Path(__file__).with_name("learn_the_first_touch_after_kickoff.py")))
            def inspect(p):
                z=read(BANK/group/p.name.replace("match-","seed-"))["records"]
                return play(p,z,plan,training,cache)
            with ThreadPoolExecutor(3) as pool:
                events=[e for rows in pool.map(inspect,paths) for e in rows]
        finally:
            cache.db.close()
            branch_cache.db.close()
            for client in branch_cache.specialists.values():
                client.db.close()
        result=report(events)
        save(OUT/(group+"-result.json"),result)
        save(OUT/(group+"-choices.json"),events)
        passed &= result["passed"]
        print(group,result,flush=True)
    save(OUT/"decision.json",dict(advance=passed))


if __name__=="__main__":
    main()
