"""Compare four defensive plans with one-token labels balanced independently of display position."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import dist, isfinite
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_danger_receipt_evals import ARMS
from hard_danger_receipt_pack import STUDY
from hard_evals import check, read, signature, verified_game
from hard_event_metrics import screened
from learn_when_to_keep_defensive_run import summary
from match_store import save
from phase_controls import keys_for
from shot_preparation import M, metres
from test_switch_when_teammate_is_closer import OUT as PRIOR, sources


OUT=STUDY/"danger-receipts/defensive-plan-letters"
SYSTEM=("You coach the blue team in a football match. Your team defends the left goal. The player marked @ "
        "is under your control. Opponents can shoot, pass, or carry. Pick the defensive plan that gives "
        "them the smallest chance to score. Preserve your midfield and back line when they already contain "
        "the attack. Reply with the single letter of the plan.")
LETTERS="ABCD"
PERMUTATION=(0,2,3,1)


def plans(s,key):
    active=s["active"]
    carrier=s["possession"][1]
    point=metres(s["theirs"][carrier])
    ours={j:metres(p) for j,p in enumerate(s["ours"]) if j and s["ours_active"][j]}
    other=min((dist(p,point),j) for j,p in ours.items() if j!=active)
    screen=[j for j in ours if screened(s,j,carrier)]
    mark=min((dist(ours[active],metres(p)),j) for j,p in enumerate(s["theirs"]) if j and j!=carrier and s["theirs_active"][j])
    movement=keys_for(False,True)[key].replace("_"," ")
    goal_side=ours[active][0] < point[0]
    intro=(f'We lead {s["score"][0]}–0. ' if s["score"][0] else 'Score 0–0. ')+(
        f'Their #{carrier} just received a central ball {dist(point,(-M,0)):.0f} m from goal. @ #{active} '
        f'is {dist(ours[active],point):.1f} m away, {"goal-side" if goal_side else "upfield"} of the ball. '
        f'Our #{other[1]} is {other[0]:.1f} m from the ball. The closest other attacker to @, '
        f'#{mark[1]}, is {mark[0]:.1f} m away. '
        +("The direct shooting lane is covered by "+", ".join(f"#{j}" for j in screen)+"." if screen else
          "The direct shooting lane is open."))
    return intro, (f"Keep the current assignment. Use {movement} with #{active} and let teammates hold their roles.",
                   "Change the player you control. The game assigns the next defender and the previous one resumes marking.",
                   f"Close with #{active}. Send this defender after their carrier for 0.4 seconds.",
                   f"Close with a teammate. Keep manual control of #{active} while another defender chases for 0.4 seconds.")


def presentations(intro,descriptions):
    for p in range(4):
        keys={LETTERS[i^PERMUTATION[p]]:ARMS[i] for i in range(4)}
        menu=[f"{LETTERS[i^PERMUTATION[p]]}. {descriptions[i]}" for i in [slot^p for slot in range(4)]]
        yield intro+"\n"+"\n".join(menu),keys


def sample(client,s,key):
    from hosted_inkling import chat,tinker,token_spans_to_tinker_model_input
    tokens={k:client.tokenizer.encode_ordinary(k) for k in LETTERS}
    check(all(len(v)==1 for v in tokens.values()),"Expected one token per plan")
    header=[client.tokenizer.encode_special(k) for k in ("message_model","content_text")]
    samples=[]
    for text,mapping in presentations(*plans(s,key)):
        messages=[dict(role="system",content=SYSTEM),dict(role="user",content=text)]
        spans,_=client.renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(messages))
        prefix=token_spans_to_tinker_model_input(spans).to_ints()+header
        jobs={k:client.sampler.compute_logprobs(tinker.ModelInput.from_ints(prefix+ids),prompt_logprobs_last_n=1)
              for k,ids in tokens.items()}
        values={mapping[k]:task.result()[-1] for k,task in jobs.items()}
        check(all(isfinite(x) for x in values.values()),"Missing plan log probability")
        samples.append(values)
    return samples


def main():
    from hosted_inkling import HostedInkling
    fixtures=sources()
    cp=(STUDY/"players/challenger/sampler-checkpoint.txt").read_text().strip()
    client=HostedInkling(cp)
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(fixtures={k:list(map(str,v)) for k,v in fixtures.items()},
        checkpoint=cp,system=SYSTEM,evaluator=signature(Path(__file__)),method="Each plan takes every letter "
        "and every menu position once. Each letter takes each display position once. Compare choosing the "
        "largest average log probability with requiring all four relabelings to agree on changing the original "
        "plan. Select only a public rule saving goals and preserving secure regains and attacking goals. Apply "
        "the identical gate on different archived seeds. No live policy can advance from this replay alone."))
    reports={}
    for group,paths in fixtures.items():
        src=STUDY/"danger-receipts/challenger" if group=="public" else PRIOR/"archive-replays"
        dest=OUT/group
        dest.mkdir(exist_ok=True)
        def evaluate(path):
            result=read(src/path.name)
            check(result["hashes"]["source"]==signature(path),"Different native match")
            if not result["events"]:
                return []
            rows=verified_game(path.parent,result["seed"])["decisions"]
            output=[]
            for e in result["events"]:
                t=e["tick"]
                r=rows[t]
                file=dest/f'{result["seed"]}-{t}.json'
                if not file.is_file():
                    scores=sample(client,r["state"],r["reply"]) if r["reply"]!="w" else []
                    save(file,dict(scores=scores,usual=r["reply"]))
                samples=read(file)["scores"]
                choices={key:"usual" for key in ("mean","unanimous")}
                if samples:
                    picks=[max(v,key=v.get) for v in samples]
                    choices["mean"]=max(ARMS,key=lambda a:sum(v[a] for v in samples))
                    if len(set(picks))==1:
                        choices["unanimous"]=picks[0]
                output.append(dict(arms=e["arms"],choices=choices))
            return output
        with ThreadPoolExecutor(4) as pool:
            rows=[r for batch in pool.map(evaluate,paths) for r in batch]
        results={}
        for rule in ("mean","unanimous"):
            choices=[r["choices"][rule] for r in rows]
            v=summary(rows,choices)
            v["actions"]=Counter(choices)
            v["passed"]=v["changed"]>=3 and v["after"]<v["before"] and v["regains"]>=v["original_regains"] and v["goals"]>=v["original_goals"]
            results[rule]=v
        if group=="public":
            accepted=[k for k,v in results.items() if v["passed"]]
            picked=min(accepted,key=lambda k:(results[k]["after"],-results[k]["regains"])) if accepted else None
            frozen_json(OUT/"selected.json",dict(rule=picked))
        reports[group]=results
        save(OUT/"results.json",reports)
        print(group,results,flush=True)
    save(OUT/"decision.json",dict(advance=bool(picked and reports["archived"][picked]["passed"]),rule=picked))


if __name__=="__main__":
    main()
