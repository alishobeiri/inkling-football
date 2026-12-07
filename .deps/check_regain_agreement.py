"""Measure a conservative change that both the short-term and full-match Inkling prompts endorse."""
from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from finish_regain_pass_or_carry import OUT
from play_crowded_warning import read
from score_regain_match_policy import POLICY,HELD,assess,data

DEST=OUT/'agreement-between-prompts'


def main():
    DEST.mkdir(exist_ok=True)
    frozen_json(DEST/'design.json',dict(method='Before reading held results, require both the five-second outlook prompt and the terminal-reward trained Inkling to choose the alternative button. Otherwise keep the ordinary Inkling action. Use results from the exact same paired opening, and require the full match gate in all three held sets before any prospective rollout.'))
    results={}
    for group in HELD:
        dense=OUT/'five-second-outlook'/(group+'-choices.json')
        trained=POLICY/('trained-'+group+'-choices.json')
        wait(dense);wait(trained)
        left={r['seed']:r['choice'] for r in read(dense)}
        right={r['seed']:r['button'] for r in read(trained)}
        rows=data(group)
        picks={r['seed']:(left[r['seed']] if left[r['seed']]==right[r['seed']] else r['tag']['original'])
               if r['tag'] else None for r in rows}
        s=assess(rows,picks);s['disagreements']=sum(left[k]!=right[k] for k in left)
        results[group]=s
        frozen_json(DEST/(group+'.json'),dict(assessment=s,picks=[dict(seed=k,button=v) for k,v in picks.items()]))
    result=dict(qualified=all(v['qualified'] for v in results.values()),groups=results)
    frozen_json(DEST/'decision.json',result)
    print('Agreement',result['qualified'],[s['changes'] for s in results.values()],flush=True)


if __name__=='__main__':
    main()
