"""Test one-token action descriptions with both the letter assignment and display order balanced."""
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path

from compare_clean_defenses import frozen_json
from hard_evals import check, read, signature
from hard_regain_replay_pack import PACKS, STUDY, TASK
from hard_replay_evals import grade, pack
from match_store import save
from phase_controls import prompt_keys
from sampling_protocol import MENU_SUFFIX, displayed_keys


OUT = STUDY/"anonymous-action-choices"
INSTRUCTION = " Reply with the single letter attached to the action you choose."


def variants(text,system):
    keys=list(displayed_keys(text,prompt_keys(system)))
    check(len(keys)==2,"Expected two replayable alternatives")
    intro,tail=text.split(keys[0]+"=",1)
    a,b=tail.split(" | ")
    check(b.startswith(keys[1]+"="),"Unexpected second label")
    descriptions={keys[0]:a,keys[1]:b[len(keys[1])+1:]}
    for assignment in (keys,keys[::-1]):
        mapping=dict(zip(("A","B"),assignment))
        for order in (("A","B"),("B","A")):
            yield intro+" | ".join(letter+"="+descriptions[mapping[letter]] for letter in order),mapping


def choose(client,case):
    from hosted_inkling import chat, tinker, token_spans_to_tinker_model_input
    tokens={k:client.tokenizer.encode_ordinary(k) for k in ("A","B")}
    check(all(len(ids)==1 for ids in tokens.values()),"Letters must each be a single model token")
    header=[client.tokenizer.encode_special(n) for n in ("message_model","content_text")]
    system=case["system"].removesuffix(MENU_SUFFIX)+INSTRUCTION
    scores={k:[] for k in case["buttons"]}
    for text,mapping in variants(case["observation"],case["system"]):
        messages=[dict(role="system",content=system),dict(role="user",content=text)]
        spans,_=client.renderer.render_for_completion(chat.OpenAIMessage.from_openai_chat_dicts(messages))
        prefix=token_spans_to_tinker_model_input(spans).to_ints()+header
        jobs={k:client.sampler.compute_logprobs(tinker.ModelInput.from_ints(prefix+ids),prompt_logprobs_last_n=1)
              for k,ids in tokens.items()}
        for letter,job in jobs.items():
            score=job.result()[-1]
            check(score is not None and isfinite(score),"Invalid hosted letter score")
            scores[mapping[letter]].append(score)
    return scores


def main():
    from hosted_inkling import HostedInkling
    checkpoint=(STUDY.parent/"players/current/sampler-checkpoint.txt").read_text().strip()
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(checkpoint=checkpoint,packs={k:signature(p/"manifest.json") for k,p in PACKS.items()},
        evaluator=signature(Path(__file__)),method="Use the original tactical descriptions. Relabel the two actions "
        "A and B, scoring both letter assignments and both menu orders with the same hosted checkpoint. Compare "
        "the highest mean score across all four presentations with requiring both assignments to agree. When "
        "the assignments disagree, use the original native action for the conservative version. Select on "
        "public by the established strict loss, outlet, exit, goal and minimum-change criteria. Report both "
        "rules on the archive and allow only a passing public selection to advance."))
    client=HostedInkling(checkpoint)
    report={}
    for group in ("public","archived"):
        cases,answers=pack(PACKS[group])
        (OUT/group).mkdir(exist_ok=True)
        def one(case):
            path=OUT/group/(case["id"]+".json")
            if not path.exists():
                save(path,choose(client,case))
            scores=read(path)
            usual=answers[case["id"]]["usual"]
            overall=max(scores,key=lambda k:sum(scores[k]))
            winners=[max(scores,key=lambda k:sum(scores[k][i:i+2])) for i in (0,2)]
            return case["id"],dict(mean=overall,consensus=winners[0] if winners[0]==winners[1] else usual)
        with ThreadPoolExecutor(4) as pool:
            choices=dict(pool.map(one,cases))
        result={}
        for rule in ("mean","consensus"):
            picks={k:v[rule] for k,v in choices.items()}
            r=grade(cases,answers,picks)["tasks"][TASK]
            a,b=r["usual"],r["candidate"]
            ok=(r["changes"]>=5 and b["lost_3s"]<a["lost_3s"] and b["goals_against"]<=a["goals_against"]
                and all(b[k]>=a[k] for k in ("goals_for","controlled_exit_8s","secure_outlet_3s")))
            result[rule]=dict(passed=ok,picks=picks,counts=b,changes=r["changes"],turnovers=r["turnover_3s"])
        if group=="public":
            eligible=[k for k,v in result.items() if v["passed"]]
            selected=max(eligible,key=lambda k:(-result[k]["counts"]["lost_3s"],result[k]["counts"]["secure_outlet_3s"])) if eligible else None
            frozen_json(OUT/"selected.json",dict(rule=selected))
        report[group]=result
        save(OUT/"results.json",report)
        print(group,{k:{n:v for n,v in r.items() if n!="picks"} for k,r in result.items()},flush=True)
    save(OUT/"decision.json",dict(rule=selected,advance=bool(selected and report["archived"][selected]["passed"])))


if __name__=="__main__":
    main()
