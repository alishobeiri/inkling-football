"""Play the once-per-game and recurring pass-or-carry contexts from kickoff on new hard seeds."""
from random import Random
import shutil
import sys

from bootstrap_support_role import wait
from compare_clean_defenses import frozen_json
from finish_regain_pass_or_carry import KICK,OUT
from match_store import save
from play_counterattack_assignment import stage,CURRENT
from play_crowded_warning import read
from qualify_inkling import ROOT,file_hash
from regain_pass_or_carry import SYSTEM
from score_regain_match_policy import POLICY,rank
from study_second_defender import LEDGER

LIVE=OUT/'fresh-hard-matches'


def design():
    LIVE.mkdir(exist_ok=True)
    path=LIVE/'design.json'
    if path.exists():return read(path)
    used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
    rng=Random('ground pass or carry whole-match qualification, independent seeds')
    seeds=[]
    while len(seeds)<80:
        s=rng.randrange(30000000,1900000000)
        if s not in used and s%2==len(seeds)%2:
            seeds.append(s);used.add(s)
    frozen_json(path,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
        confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],profile=file_hash(CURRENT/'features.json'),
        method='Every candidate and the selected player play from identical kickoffs. Test recurring plain pass/carry prompts at eligible own-half regains separated by at least five simulator seconds. Separately run the best one-off candidate from training/tuning only on these same fresh seeds. For the one-off candidate prioritize the terminal-reward adapter only if its tuning rank beats both its initial distribution and the cross-fitted plain/forecast winner on the separate tuning cohort; otherwise use the training-selected plain/forecast. Compare the first group of forty with the usual scorer. Run another forty only if the win, clean win, concession and goal-difference criterion is met. Deploy only after both forties, with the additional precommitted held-fixture qualification for the one-off strategy.'))
    return read(path)


def prepare(mode):
    dest=LIVE/mode/'player';dest.mkdir(parents=True,exist_ok=True)
    cfg=dict(system=SYSTEM,kick=read(KICK)['models']['raw'])
    name='geometry'
    if mode=='recurring':
        cfg['cooldown_ticks']=50
    else:
        selected=read(POLICY/'training-selection-120.json')['selected']
        name=selected
        from score_regain_match_policy import data,assess,geometry
        learned=OUT/'full-time-reward-adapter'
        history=read(learned/'learning.json')
        tuning=data('separate')
        if selected=='geometry':picks=geometry('separate')
        else:picks={r['seed']:r['button'] for r in read(POLICY/'cross-fitted-120-choices.json')}
        usable=history['better_on_tuning'] and rank(history['epochs'][history['best_trained_epoch']-1])>rank(assess(tuning,picks))
        if usable:
            name='adapter';cfg['sampler']=(learned/'sampler-checkpoint.txt').read_text().strip()
        elif selected=='forecast':cfg['head']=read(POLICY/'fit-120.json')['head']
    fs=read(CURRENT/'features.json');fs['lead_contact']['regain_match_read']=cfg
    frozen_json(dest/'features.json',fs)
    for n in ('tactics.txt','sampler-checkpoint.txt'):
        if not (dest/n).exists():shutil.copyfile(CURRENT/n,dest/n)
        assert file_hash(dest/n)==file_hash(CURRENT/n)
    frozen_json(dest.parent/'candidate.json',dict(name=name,feature_sha256=file_hash(dest/'features.json')))
    return dest,name


def main(mode):
    assert mode in ('recurring','one-off')
    d=design()
    if mode=='one-off':
        for p in (POLICY/'training-selection-120.json',OUT/'full-time-reward-adapter/sampler-checkpoint.txt'):wait(p)
    dest,name=prepare(mode);root=dest.parent;results={}
    for group in ('screen','confirmation'):
        # The shared incumbent is written only by the recurring screen. Later stages
        # independently create their baseline unless another completed one is available.
        if group=='screen' and mode=='one-off':
            for i in (1,2):wait(LIVE/'recurring'/f'{group}-{i}/current/verified-decisions.json')
        shared=LIVE/'recurring'
        baseline=shared if group=='screen' or all((shared/f'confirmation-{i}/current/verified-decisions.json').exists() for i in (1,2)) else root
        result=stage(group,d[group],root=root,participant=dest,tag_name='regain_match_read',baseline_root=baseline)
        results[group]=result
        if mode=='one-off':assert result['actions']['offers']<=40 and result['actions']['changes']==result['changed_matches']
        if not result['passed']:break
    ok=len(results)==2 and all(z['passed'] for z in results.values())
    if mode=='one-off' and ok:
        held=OUT/'full-time-reward-adapter/decision.json' if name=='adapter' else POLICY/'decision.json'
        wait(held);ok=read(held)['qualified']
    report=dict(qualified=ok,candidate=name,stages={k:v['totals'] for k,v in results.items()})
    frozen_json(root/'decision.json',report)
    print(mode,report,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
