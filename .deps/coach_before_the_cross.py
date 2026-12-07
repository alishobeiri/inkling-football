"""Ask both coaches how to present a short press using the first matched replay cohort."""
from pathlib import Path
import json

from audit_contested_first_touches import sources
from bootstrap_support_role import wait
from match_store import load_match,save
from play_crowded_warning import read
from probe_pressure_before_cross import OUT
from qualify_inkling import ROOT
from sampling_protocol import MENU_SUFFIX
from wing_press_value import SYSTEM

FOLDER=OUT/'coaching'


def main():
    from dotenv import load_dotenv
    from football_loop import coach
    load_dotenv(ROOT/'.env')
    FOLDER.mkdir(exist_ok=True)
    wait(OUT/'unranked-hosted-choices/screen.json')
    final=FOLDER/'fable.txt'
    if final.exists():
        publish(final)
        return
    physical=read(OUT/'physical-results.json')['screen']
    played=read(OUT/'unranked-hosted-choices/screen.json')
    actions={(r['seed'],r['tick']):r for r in played['choices']}
    examples={'helped':[],'hurt':[]}
    for p in sorted((OUT/'screen').glob('match-*.json')):
        for r in read(p):
            choice=actions[r['seed'],r['tick']]
            usual,tested=choice['baseline'],choice['selected']
            if tested['ga']!=usual['ga']:
                name='helped' if tested['ga']<usual['ga'] else 'hurt'
                if len(examples[name])<4:
                    examples[name].append(dict(situation=r['info'],button=choice['arm'],usual=usual,tested=tested))
    evidence=dict(physical=physical,choice=played['summary'],examples=examples)
    save(FOLDER/'evidence.json',evidence)
    context=('Write only a brief instruction (at most 55 words) for a single football decision while their winger '
             'has the ball. The two choices displayed are the ordinary button and whichever of personal pressure '
             'or calling a teammate had a better estimated return in similar replay positions. Each option lists '
             'five-second odds of winning the ball back and allowing a shot or header. Distances to the winger and '
             'covering distance to the inside runner are visible. Pressure remains held until released; another choice '
             'is offered when the carrier changes or after 0.6 seconds. Preserve room for ordinary action. Do not '
             'invent exact thresholds, change the action set, or generalize five-second trials into match wins. '
             'Evidence uses matched hard snapshots and the same subsequent recorded buttons. The unranked player '
             'had a three-button choice without odds. '+json.dumps(evidence))
    if not final.is_file():
        advice=coach([load_match(p) for p in sources()['screen'][:2]],FOLDER,context)
        final.write_text(advice.strip()+'\n')
    publish(final)


def publish(final):
    # The coach also supplies an editorial note explaining what it changed in Astra's advice.
    # Keep that note in the raw response and give only the tactical paragraph to the player.
    tactical=final.read_text().strip().split('\n\n')[0]
    (FOLDER/'system.txt').write_text(SYSTEM.removesuffix(MENU_SUFFIX)+' '+tactical+MENU_SUFFIX)
    print(tactical,flush=True)


if __name__=='__main__':
    main()
