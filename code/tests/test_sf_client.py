import unittest
from unittest.mock import patch

import sf_client


class UsageTests(unittest.TestCase):
    def setUp(self):
        sf_client.reset_usage()

    def tearDown(self):
        sf_client.reset_usage()

    @patch("sf_client.get_api_key", return_value="test-key")
    @patch("sf_client.request_json")
    def test_missing_usage_is_not_presented_as_token_billing(self, request_json, _get_key):
        request_json.return_value = {"data": []}
        sf_client._post("/embeddings", {"input": ["退货", "运费"]})

        usage = sf_client.usage_snapshot()
        self.assertEqual(usage["calls"], 1)
        self.assertEqual(usage["embedding_calls"], 1)
        self.assertEqual(usage["input_chars"], 4)
        self.assertEqual(usage["responses_with_usage"], 0)
        self.assertEqual(usage["total_tokens"], 0)
        self.assertIn("不做字符换算", sf_client.format_usage_summary())

    @patch("sf_client.get_api_key", return_value="test-key")
    @patch("sf_client.request_json")
    def test_reported_usage_is_kept_separate_from_input_chars(self, request_json, _get_key):
        request_json.return_value = {"results": [], "usage": {"total_tokens": 7}}
        sf_client._post("/rerank", {"query": "abc", "documents": ["12345"]})

        usage = sf_client.usage_snapshot()
        self.assertEqual(usage["rerank_calls"], 1)
        self.assertEqual(usage["input_chars"], 8)
        self.assertEqual(usage["responses_with_usage"], 1)
        self.assertEqual(usage["total_tokens"], 7)
        self.assertIn("服务商返回", sf_client.format_usage_summary())

    @patch("sf_client.save_cache")
    @patch("sf_client._post")
    def test_cache_hit_does_not_count_as_api_call(self, post, _save_cache):
        cached_vector = [0.1, 0.2]
        cache = {sf_client._cache_key("已缓存"): cached_vector}
        with patch("sf_client.load_cache", return_value=cache):
            vectors = sf_client.embed_texts(["已缓存"])

        self.assertEqual(vectors, [cached_vector])
        post.assert_not_called()
        usage = sf_client.usage_snapshot()
        self.assertEqual(usage["calls"], 0)
        self.assertEqual(usage["cache_hits"], 1)


if __name__ == "__main__":
    unittest.main()
