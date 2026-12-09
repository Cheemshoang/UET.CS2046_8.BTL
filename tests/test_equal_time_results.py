import unittest

from scripts.render_equal_time_results import interval


class EqualTimeIntervalsTests(unittest.TestCase):
    def test_color_reversed_pairs_stay_together(self):
        # Every opening has one win and one loss: resampling pairs stays at 50%.
        self.assertEqual(interval([[.5] * 25, [.5] * 25]), [.5, .5])

    def test_strata_keep_their_original_weights(self):
        self.assertEqual(interval([[0.0] * 25, [1.0] * 50]), [2 / 3, 2 / 3])


if __name__ == '__main__':
    unittest.main()
