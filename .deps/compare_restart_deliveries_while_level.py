"""Offer the three delivery types while a clean sheet still needs its opening goal."""
from choose_a_driven_free_kick import reconsider as choose_delivery
from reassess_speed_after_braking import reconsider as sprint


def reconsider(game, t, usual, choose):
    if game["decisions"][t]["state"]["score"] == [0,0]:
        return choose_delivery(game,t,usual,choose)
    return sprint(game,t,usual,choose)
