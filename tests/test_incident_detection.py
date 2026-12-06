import unittest
from collections import Counter

import numpy as np
import pandas as pd

from ss7lab.incident_detection import FEATURES, decisions, group_labels, prepare, truth
from ss7lab.monitor import decode, encode, key, link_health_features
from ss7lab.network import Engine, Topology
from ss7lab.simulator import FAULT_CLASSES, schedule


class TestIncidentDetection(unittest.TestCase):
    def test_schedule_adds_faults_without_changing_existing_episodes(self):
        topo = Topology(70101)
        existing = schedule(topo, np.random.default_rng(270101), 720)
        expanded = schedule(topo, np.random.default_rng(270101), 720, technical_faults=True)
        self.assertEqual(expanded[:len(existing)], existing)
        self.assertEqual({e.kind for e in expanded if e.kind in FAULT_CLASSES}, set(FAULT_CLASSES))
        for node in topo.monitored:
            episodes = sorted((e.start, e.stop) for e in expanded if e.node == node)
            self.assertTrue(all(left[1] <= right[0] for left, right in zip(episodes, episodes[1:])))

    def test_link_health_comes_from_observed_counters(self):
        topo = Topology(42)
        topo.fault_telemetry_enabled = True
        engine = Engine(topo, 900)
        sender, peer = next(iter(topo.links))
        engine.link_error_rates[sender, peer] = 1.0
        result = []
        engine._hop((sender, peer), 0, "sms", 3, 100, result.append, "data")
        engine.run(10)
        self.assertEqual(result, [False])
        secret = key(1, sender)
        counters = engine.stats[0, sender]
        payload = encode(topo, sender, 0, counters, secret)
        observed = decode(topo, sender, 0, payload, secret)
        self.assertAlmostEqual(link_health_features(observed, len(topo.adj[sender]))["link_errors"], np.log1p(3))
        self.assertEqual(link_health_features(Counter(), 2)["link_active_fraction"], 0)

    def test_predictors_exclude_truth_and_use_past_contiguous_windows(self):
        rows = [{**dict.fromkeys(FEATURES, float(t)), "seed": 1, "nid": 0, "role": "SP",
                 "t": t, "attack": "normal", "fault": "normal", "fault_episode": -1}
                for t in (0, 1, 2, 3, 5, 6, 7, 8)]
        raw = pd.DataFrame(rows)
        _, values = prepare(raw)
        modified = raw.assign(fault="processor_overload", fault_episode=9, severity=9)
        _, modified_values = prepare(modified)
        pd.testing.assert_frame_equal(values, modified_values)
        self.assertEqual(values["reported_link_errors_delta"].iloc[3], 2.0)
        self.assertTrue(np.isnan(values["reported_link_errors_delta"].iloc[4]))
        self.assertEqual(values["reported_link_errors_delta"].iloc[7], 2.0)
        self.assertEqual(set(group_labels(truth(modified))), {"fault"})

    def test_thresholds_select_normal_attack_and_fault(self):
        scores = np.array([[.4, .3], [.8, .15], [.2, .7], [.48, .46]])
        self.assertEqual(decisions(scores, [.5, .45], ("attack", "fault")).tolist(),
                         ["normal", "attack", "fault", "fault"])
