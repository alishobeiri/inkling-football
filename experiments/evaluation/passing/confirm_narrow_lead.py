"""Independently check a clean-win gain whose initial trial sacrificed goal difference."""
from collections import Counter
from random import Random

from compare_clean_defenses import frozen_json
from confirm_spaced_clean_results import qualifies
from match_analysis import score_totals
from match_store import save
from play_crowded_warning import read
from play_second_defender import evaluate
from qualify_inkling import ROOT,file_hash
from report_hard_outlet_iteration import differences
from study_second_defender import BASE,LEDGER,OUT as STUDY
from bootstrap_support_role import wait

SOURCE=STUDY/'narrow-lead-full-matches'
OUT=STUDY/'narrow-lead-independent'


def new_plan():
    OUT.mkdir(exist_ok=True)
    prev=read(SOURCE/'design.json')
    dest=OUT/'design.json'
    if dest.exists():return read(dest)
    used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
    first=sum(prev['repeat'],[])
    assert len(set(first))==40 and not used.intersection(first)
    rng=Random(87039733);extra=[];used.update(first)
    while len(extra)<40:
        n=rng.randrange(1000000,1900000000)
        if n not in used and n%2==len(extra)%2:extra.append(n);used.add(n)
    frozen_json(dest,dict(first=prev['repeat'],confirmation=[sorted(extra[:20]),sorted(extra[20:])],
        candidate=file_hash(SOURCE/'player/features.json'),incumbent=file_hash(BASE/'full-hard-matches/player/features.json'),
        original_failed='Initial forty improved clean wins and concessions but reduced goal difference; the initial promotion rule failed.',
        criteria='Use the forty unused opponent seeds committed before kickoff of the original screen. Compare complete matched games under the same ordinary and one-goal-lead policies. Run the second fresh forty only if the first satisfies the original criteria. Promotion requires the criteria on BOTH fresh forties and on all 120 pooled: at least as many wins, clean wins and goal difference, no extra goals conceded and strict improvement in clean wins or concessions. An exploratory pilot gain alone cannot select the new player.'))
    return read(dest)


def main():
    plan=new_plan()
    wait(SOURCE/'decision.json')
    old=read(SOURCE/'screen.json')
    assert not old['passed'] and old['totals']['support']['clean_wins']>old['totals']['current']['clean_wins']
    base=BASE/'full-hard-matches/player';candidate=SOURCE/'player'
    groups={}
    for phase in ('first','confirmation'):
        r=evaluate(OUT,base,candidate,plan,phase)
        groups[phase]=r
        if not r['passed']:
            break
    allpairs=old['pairs']+[r for score in groups.values() for r in score['pairs']]
    assert len({r['seed'] for r in allpairs})==len(allpairs)
    sums={k:score_totals([r[k] for r in allpairs]) for k in ('current','support')}
    passed=bool(len(groups)==2 and all(r['passed'] for r in groups.values()) and qualifies(*sums.values()))
    report=dict(promoted=passed,original=old['totals'],fresh={k:v['totals'] for k,v in groups.items()},
                pooled_games=len(allpairs),pooled=sums,intervals=differences([dict(current=r['current'],early_pass=r['support']) for r in allpairs]))
    frozen_json(OUT/'decision.json',report)
    ledger=read(LEDGER/'selection.json')
    if passed and (LEDGER/ledger['player']).resolve()==base.resolve():
        ledger.update(selected='Remember the covering run while protecting a one-goal lead',
            player=str(candidate.relative_to(LEDGER)),prior_player=str(base.relative_to(LEDGER)),
            paired_report=str((OUT/'decision.json').relative_to(LEDGER)),feature_sha256=file_hash(candidate/'features.json'),
            reason='Two fresh paired hard-match sets and the pooled 120 preserved wins and goal difference, with better clean wins or concessions. Inkling observes its recent covering run only when leading by one.')
    ledger['latest_narrow_lead_replication']=str((OUT/'decision.json').relative_to(LEDGER))
    save(LEDGER/'selection.json',ledger)
    print(report,flush=True)


if __name__=='__main__':
    main()
