"""Write index.html, the published labeling desk for the 40 entries, from
page.html and Crafter's own tile sprites (crafter/assets/*.png), which are
inlined so that the page needs no other image files.

    python tools/labeling/make_tasks.py && python tools/labeling/desk40/build_page.py

Publish index.html with tasks.json beside it. task_ids.json maps the
neutral codes to corpus ids and stays private.
"""
import base64
import json
from pathlib import Path

import crafter

HERE = Path(__file__).resolve().parent
ASSETS = Path(crafter.__file__).resolve().parent / "assets"
NAMES = ["water", "grass", "stone", "path", "sand", "tree", "lava", "coal", "iron", "diamond",
         "table", "furnace", "cow", "zombie", "skeleton", "arrow-left", "arrow-right", "arrow-up", "arrow-down", "sapling", "plant-ripe",
         "fence", "player-left", "player-right", "player-up", "player-down", "player-sleep",
         "health", "food", "drink", "energy", "wood", "wood_pickaxe", "stone_pickaxe",
         "iron_pickaxe", "wood_sword", "stone_sword", "iron_sword", "unknown"]

sprites = {n: "data:image/png;base64," + base64.b64encode((ASSETS / f"{n}.png").read_bytes()).decode()
           for n in NAMES}
page = (HERE / "page.html").read_text()
assert page.count("/*SPRITES*/{}") == 1
(HERE / "index.html").write_text(page.replace("/*SPRITES*/{}", json.dumps(sprites, separators=(",", ":"))))
print(f"wrote {HERE / 'index.html'} ({(HERE / 'index.html').stat().st_size / 1024:.0f} KB, {len(sprites)} sprites)")
