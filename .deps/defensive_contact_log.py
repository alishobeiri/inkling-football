"""Count the opponent's real shot contacts during a restored diagnostic branch."""
import ctypes
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from build_referee_touch_observer import OUT as LIB

class ContactLog:
    def __init__(self):
        sys.path.insert(0,str(LIB))
        import _gameplayfootball
        assert Path(_gameplayfootball.__file__).resolve()==LIB/"_gameplayfootball.so"
        self.api=ctypes.CDLL(_gameplayfootball.__file__)
        self.api.football_audit_open.argtypes=[ctypes.c_char_p]
        self.api.football_audit_step.argtypes=[ctypes.c_int]
        self.api.football_audit_step.restype=None
        self.folder=TemporaryDirectory()
        self.path=Path(self.folder.name)/"contacts"

    def start(self):assert self.api.football_audit_open(bytes(self.path))==0

    def step(self,i):self.api.football_audit_step(i)

    def shots(self):
        self.api.football_audit_open(None)
        shots=set()
        for line in self.path.read_text().splitlines():
            tag,tick,ms,side,shirt,action,touch=line.split()
            if (tag,side,action,touch)==("T","1","8","0"):shots.add((int(tick),int(ms),int(shirt)))
        return sorted(shots)
