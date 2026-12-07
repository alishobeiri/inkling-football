"""Measure final-whistle credit for one physically plausible progressive pass per match."""
import shutil
from compare_clean_defenses import frozen_json
from first_progressive_regain import SYSTEM
from fit_counterattack_exposure import OUT as STUDY
from match_store import load_match,save
from measure_first_touch_kick_window import OUT as PHASE
from play_counterattack_assignment import INITIAL,CURRENT,stage,OUT as DEFENSE
from play_crowded_warning import read
from qualify_inkling import file_hash
from study_second_defender import LEDGER

OUT=STUDY/'one-progressive-pass-to-full-time'/'verified-prompt-routing'


def main():
    dest=OUT/'player';dest.mkdir(parents=True,exist_ok=True)
    profile=read(CURRENT/'features.json')
    profile['lead_contact']['first_progressive_regain']=dict(system=SYSTEM,
                kick=read(PHASE/'kick-estimate/models.json')['models']['raw'],minimum_contact=.60)
    frozen_json(dest/'features.json',profile)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (dest/name).exists():shutil.copyfile(CURRENT/name,dest/name)
        assert file_hash(dest/name)==file_hash(CURRENT/name)
    locked=read(INITIAL/'design.json')
    frozen_json(OUT/'design.json',dict(screen=locked['screen'],confirmation=locked['confirmation'],
        method='At most once per full hard fixture, give Inkling the option of a ground pass on its first controlled pressured regain with a forward onside receiver gaining at least eight metres, at least 1.5 m lane clearance, three metres of receiving room and at least 60 percent estimated chance of a physical kick. The ordinary action must differ. Freeze scores at design time only for the reusable incumbent, never look at candidate scores for tuning. From the first different button onward use the same frozen ordinary Inkling. A changed score at full time is thereby attributable to just this one prompt at this initial state. Verify all games. Promotion requires the paired clean-defense and goal-difference standard in separate forties.'))
    results={}
    for name in ('screen','confirmation'):
        base=INITIAL if name=='screen' else DEFENSE if all((DEFENSE/f'confirmation-{i}/current/verified-decisions.json').exists() for i in (1,2)) else OUT
        r=stage(name,locked[name],root=OUT,participant=dest,tag_name='first_progressive_regain',baseline_root=base)
        assert r['actions']['offers']<=40 and r['actions']['changes']==r['changed_matches']
        changed=[]
        for pair in r['pairs']:
            seed=pair['seed']; path=next(OUT.glob(f'{name}-*/challenger/match-{seed}.json'))
            g=load_match(path)
            offers=[(i,row) for i,row in enumerate(g['decisions']) if row.get('first_progressive_regain')]
            assert len(offers)<=1
            if pair['first'] is None:continue
            t,row=offers[0];tag=row['first_progressive_regain']
            assert t==pair['first'] and row['reply']==tag['alternative']
            at_score=row['state']['score']
            baseline=load_match(base/path.parent.parent.name/'current'/path.name)
            horizons={}
            for label,end in [('15s',min(t+150,len(g['decisions']))),('full_time',len(g['decisions']))]:
                trajectories=[]
                for game in (baseline,g):
                    end_score=game['final_state']['score'] if end==len(game['decisions']) else game['decisions'][end]['state']['score']
                    trajectories.append([a-b for a,b in zip(end_score,at_score)])
                horizons[label]=trajectories
            changed.append(dict(seed=seed,tick=t,at_score=at_score,tag=tag,following_goals=horizons))
        frozen_json(OUT/(name+'-pass-returns.json'),dict(changes=changed))
        results[name]=r
        if not r['passed']:break
    promoted=len(results)==2 and all(x['passed'] for x in results.values())
    report=dict(promoted=promoted,stages={k:v['totals'] for k,v in results.items()})
    frozen_json(OUT/'decision.json',report)
    ledger=read(LEDGER/'selection.json')
    if promoted and (LEDGER/ledger['player']).resolve()==CURRENT.resolve():
        ledger.update(player=str(dest.relative_to(LEDGER)),prior_player=str(CURRENT.relative_to(LEDGER)),
            feature_sha256=file_hash(dest/'features.json'),selected='One high-readiness progressive outlet on regaining possession',
            reason='A single optional pass prompt improved defensive match outcomes on two paired hard forties while maintaining wins and goal difference.',
            paired_report=str((OUT/'decision.json').relative_to(LEDGER)))
    ledger['latest_final_whistle_regain']=str((OUT/'decision.json').relative_to(LEDGER))
    save(LEDGER/'selection.json',ledger);print(report,flush=True)


if __name__=='__main__':main()
