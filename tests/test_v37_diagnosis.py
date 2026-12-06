import unittest

import numpy as np
import pandas as pd

from ss7lab import v37_diagnosis as diagnosis
from ss7lab import v37_diagnosis_study as study


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        n = 12
        self.frame = pd.DataFrame({"seed": [1] * n, "nid": [1] * n, "t": range(n)})
        for cause in diagnosis.ATTACKS:
            self.frame["baseline_" + cause] = False
        self.p = pd.DataFrame(0.0, columns=diagnosis.FAULTS, index=self.frame.index)
        self.cuts = {h: {"typed": .4, "rescue": .8} for h in diagnosis.FAULTS}
        self.gate = np.zeros(n, bool)

    def decide(self):
        return diagnosis.decide(self.frame, self.gate, self.p, self.cuts)

    def test_technical_notice_cannot_suppress_an_attack(self):
        self.p.loc[:2, "processor_fault"] = .9
        self.p.loc[3:5, "report_freeze"] = .95
        self.gate[3:6] = True
        self.frame.loc[3:5, "baseline_compromise"] = True
        result = self.decide()
        self.assertEqual(list(result.index[result.notice]), [2, 5])
        self.assertEqual(list(result.index[result.v37_notice]), [5])
        self.assertEqual(result.loc[2, "state"], "technical_fault")
        self.assertEqual(result.loc[5, "state"], "mixed")

    def test_gaps_node_boundaries_and_changing_cause_break_persistence(self):
        self.p.loc[:, "processor_fault"] = .91
        self.frame.loc[2:, "t"] += 1
        self.frame.loc[4:, "nid"] = 2
        self.p.loc[6, "processor_fault"] = 0
        self.p.loc[6, "worker_outage"] = .95
        self.assertEqual(list(self.decide().index[self.decide().technical_rescue]), [9, 10, 11])

    def test_strict_cut_and_undetermined_state(self):
        self.p.loc[:, "processor_fault"] = .8
        self.gate[0] = True
        self.p.loc[0] = 0
        result = self.decide()
        self.assertFalse(result.technical_rescue.any())
        self.assertEqual(result.loc[0, "state"], "undetermined")

    def test_calibration_excludes_extra_normal_alarms(self):
        d = self.frame.copy()
        d["attack"] = "normal"
        d["fault"] = ["none"] * 5 + list(diagnosis.FAULTS)
        self.p.loc[:4, "processor_fault"] = .96
        for i, h in enumerate(diagnosis.FAULTS, 5):
            self.p.loc[i, h] = .99
        cuts = diagnosis.calibrate([(d, self.gate, self.p)])
        res = diagnosis.decide(self.frame, self.gate, self.p, cuts)
        self.assertFalse(res.loc[d.fault.eq("none"), "technical_rescue"].any())

    def test_no_truth_or_future_needed(self):
        self.p.loc[:, "memory_leak"] = .94
        result = self.decide()
        self.frame["fault"] = "arbitrary"
        self.frame["episode"] = 9999
        self.p.loc[7:, "memory_leak"] = .01
        pd.testing.assert_frame_equal(result.iloc[:7], self.decide().iloc[:7])

    def test_episode_requires_three_windows_inside_same_episode(self):
        d = self.frame.copy()
        d["episode"] = [0, 0, 1, 1, 1] + [-1] * 7
        notices = np.zeros(len(d), bool)
        notices[[2, 4]] = True
        r = study.episode_counts(d, d.episode.ge(0), "compromise", "episode", notices)
        self.assertEqual((r["detected"], r["total"]), (1, 2))


if __name__ == "__main__":
    unittest.main()
