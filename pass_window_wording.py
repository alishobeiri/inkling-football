"""Describe the likely consequence of the current short pass and its available carry."""
from player_context import KEY_TO_ACTION
from sampling_protocol import MENU_SUFFIX

SYSTEM=("You control @. Keep possession and use onside runs to score. Judge the runner when the ball "
        "leaves the passer. A receiver beyond the offside line at that touch gives the opponents a free kick "
        "if they play it. A receiver onside at that touch may run beyond the defence to collect the ball. "
        "Choose one displayed button."+MENU_SUFFIX)
EXAMPLES=("You control @. You have a clear ground lane. If the receiver will be offside when you kick, "
          "use the displayed movement key to retain possession. If the runner will still be onside and the "
          "window is closing, use p to send them through. Choose one displayed button."+MENU_SUFFIX)

def build(mode,r):
    n=r['shirt'];k=r['k'];act=KEY_TO_ACTION[k].replace('_',' ')
    legal=r['group']=='open'
    metres=max(1,round(abs(r['margin'])))
    place='behind' if legal else 'beyond'
    label=f'#{n} projects {metres} m {place} the offside line at kick contact.'
    if mode=='consequence':
        kicker=f'play #{n} through while onside' if legal else f'pass to the offside #{n} and risk their free kick'
        carrier='keep carrying as the passing window closes' if legal else 'keep possession while the runner gets back onside'
        return SYSTEM,f'{label} p={kicker} | {k}={act} and {carrier}'
    if mode=='examples':
        state='ONSIDE now. The lane closes if you wait.' if legal else 'OFFSIDE now. The pass risks giving away the ball.'
        return EXAMPLES,f'Kick-contact forecast for #{n} is {state} p=pass | {k}={act} to keep possession'
    if mode=='preference':
        best='p' if legal else k
        why='A legal runner is open for a short pass.' if legal else 'The runner would be offside. Carry while looking for support.'
        return SYSTEM,f'{label} {why} The tactical preference is {best}. p=short pass | {k}={act}'
    raise ValueError(mode)
