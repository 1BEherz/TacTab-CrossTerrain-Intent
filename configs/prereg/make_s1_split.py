"""R3-00: S1 adaptation/evaluation split of each test map's arenas. Reads arena ids only (arenas_eff.json),
never episode files or labels. Rule: sort arena ids, shuffle with random.Random(20261031 + map_index), first
floor(n/2) -> adaptation pool, rest -> evaluation pool."""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "reports/sc2_terrain_function_v2_20261030"
split = json.loads((WORK / "map_split.json").read_text(encoding="utf-8"))
out = {"rule": __doc__.split("Rule: ")[1].strip(), "seed_base": 20261031, "maps": {}}
for name in split["test"]:
    ids = sorted(a["arena_id"] for a in json.loads((WORK / "maps" / name / "arenas_eff.json").read_text(encoding="utf-8"))["arenas"])
    rng = random.Random(20261031 + split["map_index"][name])
    order = ids[:]
    rng.shuffle(order)
    half = len(order) // 2
    out["maps"][name] = {"map_index": split["map_index"][name], "n_arenas": len(ids),
                         "adaptation": sorted(order[:half]), "evaluation": sorted(order[half:])}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out["maps"]))
