import unittest

from bayesian_test import BetaPosterior, analyze, load_experiment, probability_variant_better


class BayesianABTests(unittest.TestCase):
    def test_posterior_mean(self):
        posterior = BetaPosterior(5, 10)
        self.assertAlmostEqual(posterior.mean, 6 / 12)

    def test_credible_interval_is_ordered(self):
        interval = BetaPosterior(50, 100).credible_interval(samples=2000)
        self.assertLess(interval[0], interval[1])
        self.assertTrue(0 < interval[0] < 1)

    def test_strong_variant_has_high_probability(self):
        control = BetaPosterior(80, 1000)
        variant = BetaPosterior(120, 1000)
        probability = probability_variant_better(control, variant, samples=5000, seed=4)
        self.assertGreater(probability, 0.95)

    def test_analyze_returns_result(self):
        result = analyze(82, 1000, 91, 1000, samples=3000, seed=2)
        self.assertGreater(result.variant_rate, result.control_rate)
        self.assertGreater(result.probability_variant_better, 0.5)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            BetaPosterior(11, 10)
        with self.assertRaises(ValueError):
            BetaPosterior(1, 2).credible_interval(level=1.0)
        with self.assertRaises(ValueError):
            probability_variant_better(BetaPosterior(1, 2), BetaPosterior(1, 2), samples=0)

    def test_csv_loader(self):
        self.assertEqual(load_experiment("data/experiment.csv"), (820, 10000, 910, 10000))


if __name__ == "__main__":
    unittest.main()
