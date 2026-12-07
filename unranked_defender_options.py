"""Have Inkling compare both suggested defensive moves without seeing which one was preferred."""
from math import dist
from defensive_demonstration_context import messages as field_messages, offer
from delivery_approach import displacement
from lead_reception import ahead, unit
from outlet_pass_intent import pair
from phase_controls import prompt_keys
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX, displayed_keys
from short_pass_projection import projected
from shot_preparation import metres

SYSTEM = ('You control @. Defend the left goal. If you can get to the ball, challenge the carrier. '
          'If a teammate can engage sooner, cover the route between the carrier and goal. '
          'Choose the displayed button that best protects our goal.' + MENU_SUFFIX)


def attach_outcomes(text,tag,model):
    stats=model[tag['strength']]
    if stats[0]['n']<20:
        stats=model['all']
    n=stats[0]['n']
    by_key=dict(zip(tag['options'],stats,strict=True))
    labels=text.split(' | ')
    assert len(labels)==2
    clauses=[]
    for k,label in zip(displayed_keys(text,prompt_keys(SYSTEM)),labels,strict=True):
        c=by_key[k]
        clauses.append(label+f". In {n} similar situations: {c['goals_for']} goals for, "
            f"{c['goals_against']} conceded, {c['stable_regain_by_8s']} stable regains, "
            f"{c['their_box_entry']} opponent box entries")
    return ("Historical counts compare both moves from identical past positions with eight seconds of play after each. "
            +" | ".join(clauses))


def briefs(game,tick,tag):
    row=game['decisions'][tick]
    original_text=tag['source']
    s = row['state']
    me = metres(s['ours'][s['active']])
    touch = projected(s,'theirs',s['possession'][1],6)
    block = ahead(touch,unit(-54.4-touch[0],-touch[1]),3)
    model = game['features']['defend_wide_delivery']['approach_model']
    labels = {}
    ends = []
    for k in sorted(tag['options']):
        delta = displacement(s,k,6,model)
        if delta is None:
            return
        end = ahead(me,delta,1)
        ends.append(end)
        action = 'keep current movement' if k=='5' else KEY_TO_ACTION[k].replace('_',' ')
        labels[k] = f'{k}={action}, then {dist(end,touch):.1f} m from their touch and {dist(end,block):.1f} m from the block'
    if dist(*ends) < 1:
        return
    feature = dict(original=tag['original'],suggested=tag['options'],strength=tag['strength'])
    copy = dict(game,decisions=[dict(row,defensive_demonstration_context=feature)])
    compact = field_messages(copy,0)[1]['content']
    assert compact.endswith(original_text)
    intro = compact.removesuffix(original_text) + 'Estimated distances if held for 0.6 s. '
    orders = [list(labels),list(reversed(labels))]
    briefs = [intro+' | '.join(labels[k] for k in order) for order in orders]
    assert [list(displayed_keys(t,prompt_keys(SYSTEM))) for t in briefs] == orders
    counts=game['features'].get('unranked_defender_options',{}).get('outcome_counts')
    return [attach_outcomes(text,tag,counts) for text in briefs] if counts else briefs


def menu(game,tick,original):
    old=offer(game,tick,original)
    if not old:
        return
    system,source,_,facts=old
    tag=dict(original=original,options=facts['options'],strength=facts['strength'],source=source)
    if system!=game['system_prompt']:
        tag['source_system']=system
    texts=briefs(game,tick,tag)
    if texts:
        return texts,tag


def reconsider(game,tick,original,choose):
    cfg=game['features']['unranked_defender_options']
    rows=game['decisions']
    if cfg.get('only_while_leading'):
        ours, theirs = rows[tick]['state']['score']
        if ours <= theirs:
            return original
    if tick%cfg['interval'] or any(r.get('unranked_defender_options')
                                  for r in rows[max(0,tick-cfg['cooldown']+1):tick]):
        return original
    if cfg.get('only_when_trailing_ball'):
        state=rows[tick]['state']
        # Our goal is to the left. Use the ball itself, including its current offset from the carrier.
        if state['ours'][state['active']][0] <= state['ball'][0]:
            return original
    result=menu(game,tick,original)
    if not result:
        return original
    texts,tag=result
    votes=[choose(pair(cfg['system'],text)) for text in texts]
    assert len(votes)==2 and all(k in tag['options'] for k in votes)
    rows[tick]['unranked_defender_options']=dict(tag,votes=votes)
    return votes[0] if votes[0]==votes[1] else original


def messages(game,tick):
    tag=game['decisions'][tick]['unranked_defender_options']
    if tag['votes'][0]!=tag['votes'][1]:
        return pair(tag.get('source_system',game['system_prompt']),tag['source'])
    return pair(game['features']['unranked_defender_options']['system'],briefs(game,tick,tag)[0])
