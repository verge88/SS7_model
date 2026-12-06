import unittest

import numpy as np
import pandas as pd

from ss7lab import v37_operating_point as op


class OperatingPointTests(unittest.TestCase):
    def test_history_resets_at_node_and_missing_time(self):
        d = pd.DataFrame({"seed": [1]*6, "nid": [1,1,1,1,2,2], "t": [1,2,4,5,1,2]})
        z = np.array([True, True, True, True, True, False])
        np.testing.assert_array_equal(op.recent(d,z,3), [0,1,0,1,0,1])

    def test_current_attack_evidence_cannot_create_a_new_alarm(self):
        d = pd.DataFrame({"seed": [1]*3, "nid": [1]*3, "t": [1,2,3],
                          "baseline_compromise": [True,False,True]})
        r = pd.DataFrame({"alarm": [False,False,True]})
        np.testing.assert_array_equal(op.accepted(d,r,(3,2,"compromise")), [False,False,True])
