"""Resource row for the served GRU, in the same form as sprint 07-08's table.

    uv run python sprints/09-10_beyond_gbm/results/tabulate_gru.py
Reuses the sprint 07-08 row builder (that folder is not modified) and writes
resources_gru.json next to this file.
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = Path("sprints/07-08_models/results/tabulate_resources.py")

spec = importlib.util.spec_from_file_location("tab07", SRC)
tab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tab)

out = {"gru": tab.row(Path("results/parity-gru2"))}
(HERE / "resources_gru.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(json.dumps(out, indent=1, default=float))
