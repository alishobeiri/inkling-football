"""Build a separate local GRF replay module with read-only touch and whistle logging."""
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".deps/engine-build"
NATIVE = ROOT / ".deps/football/third_party/gfootball_engine/src/onthepitch"
OUT = ROOT / ".deps/referee-touch-observer"

SUPPORT = r"""
#include <cstdio>
namespace {
FILE *touchLog = nullptr;
int auditStep = -1;
}
extern "C" int football_audit_open(const char *name) {
  if (touchLog) std::fclose(touchLog);
  touchLog = name ? std::fopen(name, "w") : nullptr;
  return name && !touchLog ? -1 : 0;
}
extern "C" void football_audit_step(int step) { auditStep = step; }
static void auditTouch(char event, Match *match) {
  if (!touchLog) return;
  Team *team = match->GetLastTouchTeam();
  Player *owner = match->GetLastTouchPlayer();
  const auto &players = team->GetAllPlayers();
  for (size_t i = 0; i < players.size(); ++i) {
    if (players[i] == owner) {
      std::fprintf(touchLog, "%c %d %lu %d %zu %d %d\n", event, auditStep,
                   match->GetActualTime_ms(), team->GetID(), i,
                   int(owner->GetCurrentFunctionType()), int(owner->GetLastTouchType()));
      return;
    }
  }
}
"""


PASS_LOG = r"""
void auditPass(Match *match, Team *team, Player *passer, Player *initial,
               Player *refined, Player *selected, float angle, int frame) {
  if (!touchLog) return;
  auto index = [&](Player *p) {
    const auto &players = team->GetAllPlayers();
    auto it = std::find(players.begin(), players.end(), p);
    return it == players.end() ? -1 : int(it - players.begin());
  };
  std::fprintf(touchLog, "P %d %lu %d %d %d %d %d %d %.6f %d\n", auditStep,
               match->GetActualTime_ms(), team->GetID(), index(passer),
               int(passer->GetCurrentFunctionType()), index(initial),
               index(refined), index(selected), angle, frame);
}
"""


SHAPE_LOG = r"""
  const auto& shirts = team->GetAllPlayers();
  const auto facing = passer->GetBodyDirectionVec().Get2D().GetNormalized(0);
  const auto velocity = passer->GetMovement().Get2D();
  for (size_t j = 0; j < shirts.size(); ++j) {
    if (shirts[j] == passer || !shirts[j]->IsActive()) continue;
    const auto bearing = (shirts[j]->GetPosition() - passer->GetPosition()).Get2D().GetNormalized(0);
    std::fprintf(touchLog, "B %d %lu %d %d %zu %.6f %.6f %.6f\n", auditStep,
                 match->GetActualTime_ms(), team->GetID(), index(passer), j,
                 facing.GetDotProduct(bearing), velocity.GetNormalized(0).GetDotProduct(bearing), velocity.GetLength());
  }
"""

POSE_SAMPLE = r"""
extern "C" void football_audit_reset_pose() { poseMatch = nullptr; }
extern "C" int football_audit_pose(int side, int shirt, int target, float *pose) {
  if (!poseMatch || !pose || side < 0 || side > 1) return 0;
  const auto& players = poseMatch->GetTeam(side)->GetAllPlayers();
  if (shirt < 0 || target < 0 || shirt >= int(players.size()) || target >= int(players.size())
      || shirt == target) return 0;
  auto from = players[shirt];
  const auto bearing = (players[target]->GetPosition() - from->GetPosition()).Get2D().GetNormalized(0);
  const auto motion = from->GetMovement().Get2D();
  pose[0] = from->GetBodyDirectionVec().Get2D().GetNormalized(0).GetDotProduct(bearing);
  pose[1] = motion.GetNormalized(0).GetDotProduct(bearing);
  pose[2] = motion.GetLength();
  return 1;
}
"""


PHASE_SAMPLE = r"""
extern "C" int football_audit_motion_phase(int side, int shirt, int *sample) {
  if (!poseMatch || !sample || side < 0 || side > 1) return 0;
  const auto& players = poseMatch->GetTeam(side)->GetAllPlayers();
  if (shirt < 0 || shirt >= int(players.size()) || !players[shirt]->IsActive()) return 0;
  Player *player = players[shirt];
  sample[0] = int(player->GetCurrentFunctionType());
  sample[1] = player->GetCurrentFrame();
  return 1;
}
"""


def main(with_targets=False, with_shape=False, with_phase=False):
    with_shape = with_shape or with_phase
    with_targets = with_targets or with_shape
    output = ROOT / ".deps/referee-pass-observer" if with_targets else OUT
    pass_log = PASS_LOG
    support = SUPPORT
    if with_shape:
        output = OUT.with_name("referee-body-observer")
        anchor = "index(refined), index(selected), angle, frame);"
        assert pass_log.count(anchor) == 1
        pass_log = pass_log.replace(anchor, anchor + SHAPE_LOG)
        support = support.replace("int auditStep = -1;", "int auditStep = -1;\nMatch *poseMatch = nullptr;")
        support = support.replace("  if (!touchLog) return;", "  poseMatch = match;\n  if (!touchLog) return;")
        support += POSE_SAMPLE
        if with_phase:
            output = OUT.with_name("referee-phase-observer")
            support += PHASE_SAMPLE
    output.mkdir(exist_ok=True)
    code = (NATIVE / "referee.cpp").read_text()
    for marker, replacement in [
        ('#include "../main.hpp"', '#include "../main.hpp"\n' + support + (pass_log if with_targets else "")),
        ("  if (match->IsInPlay() && !match->IsInSetPiece() && buffer.active == false &&",
         "  auditTouch('T', match);\n  if (match->IsInPlay() && !match->IsInSetPiece() && buffer.active == false &&"),
        ("      if (p == ballOwner) {", "      if (p == ballOwner) {\n        auditTouch('A', match);"),
        ("          // uooooga uooooga offside!", "          auditTouch('W', match);\n          // uooooga uooooga offside!"),
    ]:
        assert code.count(marker) == 1
        code = code.replace(marker, replacement)
    sources = [(NATIVE, "referee", code)]
    if with_targets:
        directory = NATIVE / "player/humanoid"
        human = (directory / "humanoid.cpp").read_text()
        anchor = "        }  // else: just stick to original"
        assert human.count(anchor) == 1
        human = human.replace(anchor, anchor + """
        extern void auditPass(Match*, Team*, Player*, Player*, Player*, Player*, float, int);
        auditPass(match, team, CastPlayer(), currentAnim.originatingCommand.touchInfo.targetPlayer,
                  tmpTargetPlayer, targetPlayer, angleDiff, currentAnim.frameNum);
""")
        sources.append((directory, "humanoid", human))
    flags = []
    for line in (BUILD / "CMakeFiles/gamelib.dir/flags.make").read_text().splitlines():
        if line.startswith(("CXX_INCLUDES =", "CXX_FLAGS =", "CXX_DEFINES =")):
            flags.extend(shlex.split(line.split("=", 1)[1]))
    link = shlex.split((BUILD / "CMakeFiles/game.dir/link.txt").read_text().strip())
    for directory, name, code in sources:
        source = output / (name + ".cpp")
        obj = output / (name + ".o")
        source.write_text(code)
        subprocess.run([link[0], *flags, "-iquote", str(directory), "-c", str(source), "-o", str(obj)], check=True)
        link.insert(link.index("libgamelib.a"), str(obj))
    link[link.index("-o") + 1] = str(output / "_gameplayfootball.so")
    subprocess.run(link, cwd=BUILD, check=True)


if __name__ == "__main__":
    main("--passes" in sys.argv[1:], "--shape" in sys.argv[1:], "--phase" in sys.argv[1:])
