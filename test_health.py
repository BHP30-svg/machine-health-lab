import unittest
from statistics import mean

import health as h


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = h.split(h.simulate())
        cls.model = h.fit(cls.train)

    def test_seed(self):
        self.assertEqual(h.simulate(), self.train + self.test)

    def test_machine_isolation(self):
        self.assertEqual(len({r[0] for r in self.train + self.test}), 2000)
        self.assertEqual((len(self.train), len(self.test)), (1600, 400))

    def test_training_statistics(self):
        for i, center in enumerate(self.model["centers"]):
            self.assertEqual(center, mean(x[i] for _, x, _ in self.train))

    def test_presets(self):
        typical = h.predict(self.model, [68, 4, 65, 1500])
        high = h.predict(self.model, [94, 10, 92, 3400])
        self.assertTrue(0 < typical < .3 < high < 1)

    def test_boundary(self):
        result = h.metrics([(.3, 1), (.4, 0), (.1, 1), (.2, 0)])
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["recall"], .5)
        self.assertAlmostEqual(result["brier"], .375)

    def test_no_alerts(self):
        self.assertIsNone(h.metrics([(.1, 1)])["precision"])

    def test_baseline_on_fixed_fixture(self):
        rate = mean(y for _, _, y in self.train)
        baseline = h.metrics([(rate, y) for _, _, y in self.test])
        scores = h.metrics([(h.predict(self.model, x), y) for _, x, y in self.test])
        self.assertLess(scores["brier"], baseline["brier"])
