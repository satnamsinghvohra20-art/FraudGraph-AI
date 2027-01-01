"""No network calls or actual merchant keys."""
import os
from unittest import TestCase
from unittest.mock import patch

from fraudgraph import merchant
from fastapi import HTTPException


class MerchantTests(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "RAZORPAY_LIVE_KEY_ID": "rzp_live_fixture",
            "RAZORPAY_LIVE_KEY_SECRET": "fixture",
            "FRAUDGRAPH_LIVE_TOKEN": "A" * 40,
            "RAZORPAY_TEST_KEY_ID": "rzp_test_fixture",
            "RAZORPAY_TEST_KEY_SECRET": "fixture",
            "FRAUDGRAPH_TEST_TOKEN": "B" * 40,
        })
        env.start()
        self.addCleanup(env.stop)
        self.auth = "Bearer " + "A" * 40

    @patch("fraudgraph.merchant.fetch_page")
    def test_modes_fail_closed(self, fetch):
        with self.assertRaises(HTTPException) as denied:
            merchant.merchant("test", authorization=self.auth)
        self.assertEqual(denied.exception.status_code, 401)
        with patch.dict(os.environ, {"RAZORPAY_LIVE_KEY_ID": "rzp_test_wrong"}):
            self.assertFalse(merchant.configured("live"))
        with patch.dict(os.environ, {"FRAUDGRAPH_TEST_TOKEN": "A" * 40}):
            self.assertFalse(merchant.configured("live"))
        fetch.assert_not_called()

    @patch("fraudgraph.merchant.time.time", return_value=1800000000)
    @patch("fraudgraph.merchant.fetch_page")
    def test_pagination_and_minimization(self, fetch, clock):
        sample = dict(amount=12345, amount_refunded=345, created_at=1799999999,
                      method="upi", currency="INR", status="captured", vpa="private@upi",
                      email="private@example.invalid", contact="private_phone")
        batch = [dict(sample, id=f"pay_{i}") for i in range(100)]
        fetch.side_effect = [batch, [batch[0], dict(sample, id="pay_x", currency="EUR"),
                                     dict(sample, id="pay_y", status="failed", method="netbanking")]]
        response = merchant.merchant("live", authorization=self.auth)
        self.assertNotIn(b"private", response.body)
        self.assertIn("no-store", response.headers["Cache-Control"])
        data = merchant.json.loads(response.body)
        self.assertEqual(data["mode"], "live")
        self.assertEqual(data["non_inr"], 1)
        self.assertEqual(len(data["payments"]), 101)
        self.assertEqual(data["payments"][0]["refunded"], 345)
        self.assertEqual(data["payments"][-1]["status"], "failed")
        self.assertEqual(fetch.call_args.args[-1], 100)

    @patch("fraudgraph.merchant.fetch_page", return_value=[])
    def test_no_sample_fallback(self, fetch):
        data = merchant.json.loads(merchant.merchant("live", authorization=self.auth).body)
        self.assertEqual(data["payments"], [])
