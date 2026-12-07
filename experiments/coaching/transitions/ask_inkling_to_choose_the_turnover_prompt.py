"""Score a real hosted choice between two already verified full-match trajectories."""
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from compare_clean_defenses import frozen_json
from compare_prompt_routes_to_full_time import OUT as AUDIT, qualifies
from first_defender_at_loss import menus
from first_disagreement_choice import SIMILARITY, history, menu
from hard_defense_rl import SYSTEM
from match_analysis import score_totals
from match_store import load_match, save
from measure_first_defender_action_values import MATCHES, FRESH
from phase_controls import prompt_keys
from play_crowded_warning import read
from sampling_protocol import displayed_keys
from test_counterattack_outlet_context import cached_player
from turnover_prompt_choice import conditions

OUT=AUDIT/'hosted-choice'


def select_row(r,folder,examples,cache):
    if r['tick'] is None:
        assert r['prior']==r['selected']
        return dict(seed=r['seed'],tick=None,scores={n:r['selected'] for n in ('selected','plain','evidence')})
    g=load_match(folder/f"match-{r['seed']}.json")
    t=r['tick'];row=g['decisions'][t];s=row['state']
    old,new=r['previous'],r['updated']
    plain,_,tag=menus(g['decisions'],t,old)
    assert plain==r['situation'] and tag==row['first_defender_at_loss'] and new==row['reply']
    facts=conditions(s,tag,new,g['features']['defend_wide_delivery']['approach_model'])
    assert r['conditions']==facts
    basic,data=menu(t,s,plain,tag['options'],old,new,facts,examples)
    assert all(set(displayed_keys(txt,prompt_keys(SYSTEM)))=={old,new} for txt in (basic,data))
    choices={'plain':cache.choose(basic,SYSTEM),'evidence':cache.choose(data,SYSTEM)}
    assert all(k in (old,new) for k in choices.values())
    chosen_prior={n:(k==old) for n,k in choices.items()}
    return dict(seed=r['seed'],tick=t,prior_key=old,selected_key=new,choices=choices,
        picked_prior=chosen_prior,scores=dict(selected=r['selected'],
        **{key:r['prior'] if v else r['selected'] for key,v in chosen_prior.items()}))


def main():
    OUT.mkdir(exist_ok=True)
    plan=read(AUDIT/'design.json')['groups']
    frozen_json(OUT/'design.json',dict(groups=plan,similarity=list(SIMILARITY),neighbors=8,method=(
        'At the first verified disagreement, ask the same hosted defensive Inkling to choose one '
        'of its two real buttons. That choice selects the corresponding prompt configuration for '
        'the rest of the match. The normal player, plain two-button explanation and two-button '
        'explanation with full-time outcomes from eight similar training matches are compared. '
        'Use only the first forty for historical examples. Choose wording if it preserves wins, '
        'clean wins, goal difference, concedes no more and improves either clean wins or goals '
        'against on the second forty. Require it to do so again on the fresh forty before new '
        'end-to-end play on unused seeds. Count every match, including identical trajectories.')))
    while not (AUDIT/'screen-disagreements.json').is_file():
        sleep(8)
    examples=history(read(AUDIT/'screen-disagreements.json'))
    assert len(examples)>=8
    frozen_json(OUT/'source-examples.json',examples)
    cache=cached_player(MATCHES/'player')
    report={};winner=None
    try:
        for group in ('confirmation','fresh'):
            p=AUDIT/(group+'-disagreements.json')
            while not p.exists():
                sleep(8)
            folder_for={s:(MATCHES/f'confirmation-{i}'/'challenger' if group=='confirmation' else FRESH/f'block-{i}')
                        for i,b in enumerate(plan[group],1) for s in b}
            rows=read(p)
            assert sorted(folder_for)==sorted(r['seed'] for r in rows) and len(rows)==40
            with ThreadPoolExecutor(4) as pool:
                used=list(pool.map(lambda r:select_row(r,folder_for[r['seed']],examples,cache),rows))
            totals={k:score_totals([r['scores'][k] for r in used]) for k in ('selected','plain','evidence')}
            if group=='confirmation':
                options=[k for k in ('plain','evidence') if qualifies(totals['selected'],totals[k])]
                def rank(k):
                    v=totals[k]
                    return (v['clean_wins'],-v['goals_against'],v['wins'],v['goals_for'])
                winner=max(options,key=rank) if options else None
                frozen_json(OUT/'chosen.json',dict(wording=winner))
            picked={k:sum(r.get('picked_prior',{}).get(k,False) for r in used) for k in ('plain','evidence')}
            passed=bool(winner and qualifies(totals['selected'],totals[winner]))
            report[group]=dict(arms=totals,picked_prior=picked,chosen=winner,passed=passed)
            save(OUT/(group+'-actions.json'),used)
            save(OUT/'results.json',report)
            print(group,report[group],flush=True)
    finally:
        cache.db.close()
        for item in cache.specialists.values():
            item.db.close()
    save(OUT/'decision.json',dict(wording=winner,advance=all(v['passed'] for v in report.values())))


if __name__=='__main__':
    main()
