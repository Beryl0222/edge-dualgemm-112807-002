"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(tensors["packed_rows"].shape[1] * 2 == events["shape"][1]+1)
        self.assertTrue(events["group_k"][-1][1] == tensors["mask"].shape[1])
        self.assertTrue(events["board_class"]["max_abs_error"] > events["board_diagnostic"]["max_abs_error"])
        self.assertTrue(tensors["x_wide"].shape[1] == 32769)
