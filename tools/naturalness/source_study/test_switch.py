import itertools
import unittest
import numpy as np
from ..register_study import open_controls
from ..harmonic_study import mixture as m
from ..c0_dynamics.excitation import prepare
from . import study as st, switch


class Exchange(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r = st.panel()[1]
        cls.s = prepare(open_controls.load(r), r["seed"])
        cls.t = np.arange(len(cls.s.control.voiced))

    def test_identity(self):
        z = switch.project(self.s, self.s, self.t, "c0")
        self.assertIs(z.version("0000"), self.s)
        q = z.version("1111")
        np.testing.assert_allclose(self.s.magnitude_h, q.magnitude_h, atol=2e-15)
        np.testing.assert_allclose(self.s.magnitude_n, q.magnitude_n, atol=2e-15)

    def test_switch_disjointness(self):
        z = switch.project(self.s, self.s, np.maximum(0, self.t - 7), "plan")
        self.assertTrue(z.diff.any())
        for k in ("lose", "gain", "0010", "0100", "0001", "1111"):
            q = z.version(k)
            car, _, energy = z.masks(k)
            self.assertTrue(np.all(q.magnitude_h[~q.control.voiced] == 0))
            np.testing.assert_array_equal(
                q.control.voiced, np.where(car, z.v, self.s.control.voiced)
            )
            np.testing.assert_allclose(
                m.power(q), np.where(energy, z.energy, z.reference), atol=1e-15
            )
        np.testing.assert_array_equal(z.masks("lose")[0] | z.masks("gain")[0], z.diff)
        with self.assertRaises(ValueError):
            switch.project(self.s, self.s, self.t[::-1], "plan")

    def test_an_interaction_is_shared(self):
        x = {k: np.array([int(k[1]) * int(k[3]), float(k[0])]) for k in switch.ARMS}
        y = switch.split(x)
        np.testing.assert_allclose(y["power"], [0.5, 0.0])
        np.testing.assert_allclose(y["carrier"], [0.5, 0.0])
        np.testing.assert_allclose(y["switch"], [0.0, 1.0])
        self.assertEqual(len(switch.ARMS), len(list(itertools.product([0, 1], repeat=4))))


if __name__ == "__main__":
    unittest.main()
