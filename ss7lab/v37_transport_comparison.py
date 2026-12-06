"""Paired KIE transport replay under all seven simulated fault families."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from . import simulator
from .flat_monitor import FlatMonitor
from . import v37_tail as v37


def run(seed, output):
    # Reuse the complete V37 generator on both paths, including probes,
    # report freeze and service policy observers. Only the collector differs.
    measures = {}
    reference = None
    cols = ["seed", "nid", "t", "attack", "episode", "fault", "fault_episode"]
    for name, monitor in (("hierarchical", simulator.Hierarchy), ("flat", FlatMonitor)):
        with TemporaryDirectory() as tmp, patch.object(simulator, "Hierarchy", monitor):
            path = Path(tmp)
            v37.world(seed, "combined", path)
            meta = json.loads((path / "transport.json").read_text())
            truth = pd.read_pickle(path / "data.pkl")[cols]
        scenario = (meta["background_digest"], meta["fault_episodes"], meta["polls"])
        if reference is None:
            reference = (scenario, truth)
        else:
            assert scenario == reference[0]
            pd.testing.assert_frame_equal(truth, reference[1])
        measures[name] = {k: meta[k] for k in ("kie_wire_bytes", "max_kie_util", "probe_wire_bytes",
                                                "polls", "received", "management_bytes")}
    data = {"seed": seed, "condition": "combined", "profile": v37.profile(seed),
            "lifetime": v37.lifetime(seed), "transport": measures}
    output.mkdir(exist_ok=True)
    (output / "transport.json").write_text(json.dumps(data, indent=2))
    print("TRANSPORT", json.dumps(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=v37.TEST)
    parser.add_argument("--out", type=Path, default=Path("result"))
    args = parser.parse_args()
    run(args.seed, args.out)
