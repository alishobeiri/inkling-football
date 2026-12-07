"""Recheck a chosen long pass when its likely receiver is already beyond the moving offside line."""
from math import dist
from moving_offside import projection
from offside_attempt import initial_request
from offside_guard import onside_outlet
from onside_passing import POWER,margin
from passing_targets import held_key,receivers,receiver_on_heading
from player_context import KEY_TO_ACTION
from protected_pass import turn
from protect_lead_pass import decide as usual_choice
from sampling_protocol import MENU_SUFFIX

SYSTEM=("You control @ and attack right. A long pass to an offside runner risks an opponent free kick. "
        "Keep the ball in play by carrying or using a supporting teammate who is onside at kick contact. "
        "Choose one displayed button."+MENU_SUFFIX)

def situation(rows,i,original):
    if original!='l' or not initial_request(rows,i):
        return None
    s=rows[i]['state'];n=s['active'];h=held_key(s)
    if not n or not h:
        return None
    pitch=receivers(s,rows[i-1]['state'] if i else None)
    shirt,x,_=receiver_on_heading(*pitch,h,POWER[original])
    if not shirt or (x-pitch[0])*54.4<2:
        return None
    line=min(margin(s,shirt),projection(s,shirt,4),projection(s,shirt,8))
    if line<.65:
        return None
    carry=turn(s)
    if not carry:
        return None
    labels={carry:'carry '+KEY_TO_ACTION[carry].replace('_',' ')+' into space'}
    outlet=onside_outlet(s,pitch)
    if outlet:
        _,aim,mate=outlet
        if mate!=shirt and max(margin(s,mate),projection(s,mate,5),projection(s,mate,8))<-.75:
            if aim==h:
                labels['p']=f'play a short ground pass toward onside #{mate}'
            elif aim!=carry:
                labels[aim]=f'turn toward onside #{mate} for a ground pass'
    labels['5']='retain the current direction and reassess the run'
    return (f'The likely long-pass receiver #{shirt} is beyond both ball and defensive line and projects '
            'beyond the line through the kick. '+' | '.join(f'{k}={v}' for k,v in labels.items()))

def messages(game,i):
    row=game['decisions'][i];s=situation(game['decisions'],i,row.get('offside_target_reply'))
    if s:
        return [dict(role='system',content=game['features']['visible_offside_target']['system']),dict(role='user',content=s)]

def decide(game,i,choose):
    fs=game['features'].copy();fs.pop('visible_offside_target')
    original=usual_choice(dict(game,features=fs),i,choose)
    if situation(game['decisions'],i,original) is None:
        return original
    game['decisions'][i]['offside_target_reply']=original
    return choose(messages(game,i))
