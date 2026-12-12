import unittest

from ccs_model.ccs_rules_v3 import area_stratum, ccs_positive, final_ccs


class CcsRulesV3Test(unittest.TestCase):
    def test_area_boundaries(self):
        self.assertEqual(area_stratum(20.001), 0)
        self.assertEqual(area_stratum(20.0), 1)
        self.assertEqual(area_stratum(16.001), 1)
        self.assertEqual(area_stratum(16.0), 2)

    def test_opacity_zero_to_two_is_negative_at_any_area(self):
        for grade in (0, 1, 2):
            for area in (0.0, 16.0, 18.0, 20.0, 50.0):
                self.assertEqual(final_ccs(grade, area), 0)

    def test_grade_three_final_diagnosis(self):
        self.assertEqual(final_ccs(3, 20.001), 0)
        self.assertEqual(final_ccs(3, 20.0), 1)
        self.assertEqual(final_ccs(3, 16.001), 1)
        self.assertEqual(final_ccs(3, 16.0), 2)
        self.assertEqual(ccs_positive(3, 20.0), 1)
        self.assertEqual(ccs_positive(2, 10.0), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            final_ccs(4, 18.0)
        with self.assertRaises(ValueError):
            area_stratum(float("nan"))
        with self.assertRaises(ValueError):
            area_stratum(-1.0)


if __name__ == "__main__":
    unittest.main()
