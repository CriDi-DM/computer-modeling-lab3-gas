import unittest
import numpy as np
from model import reflect, collide, energy, maxwell_pdf


class GasTests(unittest.TestCase):
    def test_multiple_reflections_and_exact_hits(self):
        p = np.array([[.2, .8], [.5, .5], [.5, .5]])
        v = np.array([[3., -4.], [.5, -.5], [0., 0.]])
        before = energy(v)
        reflect(p, v, 1., 0., 1.)
        np.testing.assert_allclose(p, [[.8, .8], [1., 0.], [.5, .5]])
        np.testing.assert_allclose(v, [[-3., -4.], [-.5, .5], [0., 0.]])
        self.assertEqual(energy(v), before)

    def test_collisions_conserve_energy_and_momentum(self):
        rng = np.random.default_rng(17)
        p, v = rng.uniform(0, 20, (800, 2)), rng.normal(size=(800, 2))
        e, momentum = energy(v), v.sum(axis=0)
        for _ in range(30):
            self.assertGreater(collide(p, v, rng), 0)
        np.testing.assert_allclose(v.sum(axis=0), momentum, atol=1e-11)
        self.assertAlmostEqual(energy(v) / e, 1., places=12)

    def test_collisionless_speeds_do_not_thermalize(self):
        rng = np.random.default_rng(4)
        p, v = rng.uniform(0, 20, (300, 2)), rng.normal(size=(300, 2))
        speeds = np.linalg.norm(v, axis=1)
        for _ in range(100):
            reflect(p, v, .15, 0., 20.)
            self.assertEqual(collide(p, v, rng, rate=0.), 0)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), speeds)

    def test_reproducibility(self):
        p = np.full((40, 2), 10.)
        v = np.arange(80, dtype=float).reshape(40, 2)
        a, b = v.copy(), v.copy()
        collide(p, a, np.random.default_rng(1))
        collide(p, b, np.random.default_rng(1))
        np.testing.assert_array_equal(a, b)

    def test_theory_and_invalid_parameters(self):
        x = np.linspace(0, 20, 20001)
        self.assertAlmostEqual(np.trapz(maxwell_pdf(x, 1.5), x), 1., places=6)
        self.assertEqual(maxwell_pdf(-1., 1.), 0.)
        for temperature in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                maxwell_pdf(1., temperature)
        with self.assertRaises(ValueError):
            reflect(np.zeros((1, 2)), np.zeros((1, 2)), -1., 0., 20.)
        with self.assertRaises(ValueError):
            collide(np.zeros((1, 2)), np.zeros((1, 2)), np.random.default_rng(), rate=-1)


if __name__ == '__main__':
    unittest.main()
