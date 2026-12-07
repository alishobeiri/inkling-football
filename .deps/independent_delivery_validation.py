"""Re-evaluate the risk context after selection on a third untouched set of hard seeds."""
from concurrent.futures import ThreadPoolExecutor
from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import load_match,save
from play_crowded_warning import read
from play_delivery_alternatives import OUT as PRIMARY, STUDY, LEDGER
from qualify_full_time_pass_value import play
from qualify_inkling import file_hash
from report_hard_outlet_iteration import differences

OUT=STUDY/'independent-validation'


def main():
    OUT.mkdir(exist_ok=True);candidate=PRIMARY/'player';info=read(PRIMARY/'design.json');base=LEDGER/info['base'];reserve=STUDY/'receiver-at-contact/full-hard-matches/design.json';ss=read(reserve)['groups']['fresh'];seeds=sum(ss,[])
    assert len(set(seeds))==40 and not set(seeds).intersection(sum(info['groups']['fresh']+info['groups']['screen'],[]))
    frozen_json(OUT/'design.json',dict(seeds=ss,profiles=[file_hash(p/'features.json') for p in (base,candidate)],
        method='A third paired hard validation for the frozen pass-risk context. These forty seeds were reserved before viewing any match results and are distinct from both earlier sets. Start only if the first screen passed and the newly drawn comparison finished with equal or better wins, clean wins and goal difference, no more conceded and a strict clean-win or concession improvement. Keep the prompt fixed. Report this last group separately and pool all 120 unique fixtures. Roll back if the pooled 120 no longer meet the original selection criteria; record any third-group reversal explicitly.'))
    actual={a:[] for a in ('current','forecast')}
    for j,block in enumerate(info['groups']['fresh'],1):
        for a in actual:
            for n in block:actual[a].append(load_match(PRIMARY/f'fresh-{j}'/a/f'match-{n}.json')['score'])
    assert read(PRIMARY/'screen.json')['passed'] and qualifies(*(score_totals(v) for v in actual.values()))
    with ThreadPoolExecutor(2) as pool:
        jobs=[pool.submit(play,'third',a,p,ss,OUT) for a,p in [('current',base),('forecast',candidate)]]
        for job in jobs:job.result()
    new=[]
    for j,block in enumerate(ss,1):
        for n in block:
            gs={a:load_match(OUT/f'third-{j}'/a/f'match-{n}.json') for a in actual};changed=False;offers=0
            for r in gs['forecast']['decisions']:offers+=int(bool(r.get('pass_delivery')))
            for x,y in zip(gs['current']['decisions'],gs['forecast']['decisions'],strict=True):
                assert x['state']==y['state']
                if x['reply']!=y['reply']:
                    assert y['pass_delivery']['original']==x['reply'] and y['pass_delivery']['alternative']==y['reply'];changed=True;break
            if not changed:assert gs['current']['score']==gs['forecast']['score']
            new.append(dict(seed=n,changed=changed,offers=offers,**{k:g['score'] for k,g in gs.items()}))
    totals=lambda ps:{k:score_totals([r[k] for r in ps]) for k in actual}
    sets=[read(PRIMARY/(n+'.json'))['pairs'] for n in ('screen','fresh')];alls=sum(sets,[])+new;assert len({r['seed'] for r in alls})==120
    third=totals(new);pooled=totals(alls);retained=qualifies(*pooled.values());report=dict(third=third,third_passed=qualifies(*third.values()),pooled=pooled,retained=retained,pairs=new,
        paired_intervals=differences([dict(current=r['current'],early_pass=r['forecast']) for r in alls]))
    frozen_json(OUT/'results.json',report); print('Independent forty',third,'Pooled',pooled,'Retained',retained,flush=True)

if __name__=='__main__':main()
