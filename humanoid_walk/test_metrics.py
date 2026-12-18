import unittest

from humanoid_walk.metrics import GaitMetrics


class GaitMetricsTest(unittest.TestCase):
    def evaluate(self, sequence, dx=0.0):
        contacts = {
            "L": (True, False),
            "R": (False, True),
            "B": (True, True),
            "-": (False, False),
        }
        gait = GaitMetrics(initial_x=2.0, dt=0.02)
        for step, state in enumerate(sequence, 1):
            gait.update(2.0 + step * dx, *contacts[state])
        return gait.summary()

    def test_empty_and_standing(self):
        self.assertTrue(all(value == 0 for value in self.evaluate("").values()))
        standing = self.evaluate("BBBB")
        self.assertEqual(standing["double_support_fraction"], 1.0)
        self.assertEqual(standing["alternating_steps"], 0)

    def test_same_foot_hopping(self):
        hopping = self.evaluate("LLL---LLL---", dx=0.01)
        self.assertEqual(hopping["flight_fraction"], 0.5)
        self.assertEqual(hopping["alternating_steps"], 0)

    def test_marching_and_walking(self):
        sequence = "LLLBRRRBLLLB"
        self.assertEqual(self.evaluate(sequence)["distance_m"], 0.0)
        for dx in (0.0, 0.01, -0.01):
            walking = self.evaluate(sequence, dx)
            self.assertEqual(walking["steps"], 12)
            self.assertEqual(walking["alternating_steps"], 2)
            self.assertAlmostEqual(walking["distance_m"], 12 * dx)
            self.assertAlmostEqual(walking["speed_mps"], dx / 0.02)
            self.assertEqual(walking["double_support_fraction"], 0.25)

    def test_ignore_short_contacts(self):
        self.assertEqual(self.evaluate("LLLRRBRR-LLL")["alternating_steps"], 0)
        self.assertEqual(self.evaluate("LLLRRLRRRR")["alternating_steps"], 1)


if __name__ == "__main__":
    unittest.main()
