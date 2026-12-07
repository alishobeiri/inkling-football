"""Get both coaches' next in-possession instruction from the first forty finished hard fixtures."""
import json

from bootstrap_support_role import wait
from match_store import load_match, save
from play_crowded_warning import read
from player_context import messages_at
from qualify_inkling import ROOT
from qualify_own_half_outlet_evidence import OUT

FOLDER=OUT/'coaching-after-first-forty'


def main():
    from dotenv import load_dotenv
    from football_loop import coach
    load_dotenv(ROOT/'.env')
    FOLDER.mkdir(exist_ok=True)
    final=FOLDER/'fable.txt'
    if final.exists():
        return
    wait(OUT/'paired-own-half-losses.json')
    study=read(OUT/'screen.json')
    audit=read(OUT/'paired-own-half-losses.json')['screen']
    assert audit['fixtures']==len(study['pairs'])==40
    by_seed={r['seed']:r for r in audit['games']}
    examples=[]
    games=[]
    for i,seeds in enumerate(read(OUT/'design.json')['screen'],1):
        for seed in seeds:
            first=by_seed[seed]['first']
            if not first:
                continue
            kind=first['kind']
            if sum(e['kind']==kind for e in examples)>=4:
                continue
            game=load_match(OUT/f'screen-{i}'/'challenger'/f'match-{seed}.json')
            tick=first['tick']
            message=messages_at(game,tick)[1]['content']
            examples.append(dict(kind=kind,observation=message,buttons=first['buttons'],
                                 following_eight_seconds=first['arms']))
            if len(games)<2:
                games.append(game)
    evidence=dict(whole_match=study['totals'],own_half_sequences=audit['whole'],
        following_first_changed_button=audit['immediately_after_first_changed_button'],examples=examples)
    save(FOLDER/'evidence.json',evidence)
    instruction=('Write the next version of the instruction for a player choosing between two buttons in its own half. '
        'The observation sometimes shows the fraction of similar passes that reached a teammate, lost possession '
        'in our half, or advanced. It may instead show that an earlier kick was requested and could still be pending. '
        'Preserve the gains in goals, clean wins and progressive play if supported. Treat the first-button branches '
        'as eight seconds of reactive play, and the final scores as the combined effect of every choice. '
        'Write one short standalone paragraph of at most 65 words, exclusively about making this outlet choice. '
        'Use the displayed information. Include turn back, pass back or cross only when the available button, aim '
        'and safety permit it. A backwards lob toward the keeper is generally a poor outlet. The action interface '
        'and opponents are fixed. The previous wording named an expert estimate, which the player may decline. '
        'Use the 40-fixture table as the aggregate; the two individual matches illustrate particular choices. '
        +json.dumps(evidence,separators=(',',':')))
    reply=coach(games,FOLDER,instruction)
    if not reply.strip():
        raise ValueError('Empty outlet instruction')
    final.write_text(reply.strip()+'\n')


if __name__=='__main__':
    main()
