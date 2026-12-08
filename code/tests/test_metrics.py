import unittest

from metrics import precision_at_k


class PrecisionAtKTests(unittest.TestCase):
    def test_short_result_cannot_be_perfect(self):
        # 只返回 2 条且都相关：P@5 = 2/5，而不是 2/2。
        self.assertEqual(precision_at_k(["D01", "D02"], ["D01", "D02"], 5), 0.4)

    def test_empty_result_is_zero(self):
        self.assertEqual(precision_at_k([], ["D01"], 5), 0.0)

    def test_invalid_k_is_rejected(self):
        with self.assertRaises(ValueError):
            precision_at_k(["D01"], ["D01"], 0)


if __name__ == "__main__":
    unittest.main()
