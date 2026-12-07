"""Test a first-touch escape from an impending tackle on previously unused hard opponents."""
from random import Random
import shutil

from compare_clean_defenses import frozen_json
from first_touch_escape_lane import SYSTEM
from match_store import save
from play_counterattack_assignment import CURRENT,stage
from play_crowded_warning import read
from play_regain_return_matches import LIVE
from qualify_inkling import ROOT,file_hash


ROOT_TRIAL=LIVE/'first-touch-turn'


def main():
    player=ROOT_TRIAL/'player';player.mkdir(parents=True,exist_ok=True)
    fs=read(CURRENT/'features.json')
    fs['lead_contact']['first_touch_escape_lane']=dict(system=SYSTEM)
    frozen_json(player/'features.json',fs)
    for name in ('sampler-checkpoint.txt','tactics.txt'):
        if not (player/name).exists():shutil.copyfile(CURRENT/name,player/name)
        assert file_hash(CURRENT/name)==file_hash(player/name)
    manifest=ROOT_TRIAL/'design.json'
    if not manifest.is_file():
        used={int(p.stem[6:]) for p in (ROOT/'runs').rglob('match-*.json') if p.stem[6:].isdigit()}
        for design in (LIVE/'design.json',LIVE/'while-level-or-behind/design.json'):
            prior=read(design)
            used.update(n for k in ('screen','confirmation') for block in prior[k] for n in block)
        seeds=[];rng=Random('hard football first touch run across challenge from the first whistle')
        while len(seeds)<80:
            seed=rng.randrange(30000000,1900000000)
            if seed%2==len(seeds)%2 and seed not in used:seeds.append(seed);used.add(seed)
        frozen_json(manifest,dict(screen=[sorted(seeds[:20]),sorted(seeds[20:40])],
            confirmation=[sorted(seeds[40:60]),sorted(seeds[60:])],
            method='From the kickoff while the clean sheet is intact, when an outfielder first controls the ball in our half and the normal forward run approaches a rival within 2.25 m, show an alternative side or diagonal backward run providing at least 0.75 m more room. Inkling chooses every button and can reassess its turn on up to two further ticks if the same conditions persist. Each group of forty must maintain or improve wins, clean wins, goals against and goal difference, and strictly improve clean wins or goals against.'))
    design=read(manifest);stages={}
    for name in ('screen','confirmation'):
        s=stage(name,design[name],root=ROOT_TRIAL,participant=player,tag_name='first_touch_escape_lane')
        stages[name]=s['totals']
        if not s['passed']:break
    decision=dict(qualified=len(stages)==2 and s['passed'],candidate='first-touch turn away from a challenge',stages=stages)
    save(ROOT_TRIAL/'decision.json',decision);print(decision,flush=True)


if __name__=='__main__':main()
