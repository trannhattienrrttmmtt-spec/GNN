from __future__ import annotations

import unittest
from typing import Any, Dict, List
from unittest.mock import MagicMock

import requests

from bitcoin_api_client import (
    BitcoinAPIClient,
    InvalidTxidError,
    RateLimitExceededError,
    TransactionNotFoundError,
    UpstreamAPIError,
    validate_txid,
)


TX_A = "a" * 64
TX_B = "b" * 64
TX_C = "c" * 64
TX_D = "d" * 64


def _mock_response(status_code: int = 200, json_data: Any = None, json_exc: Exception = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if json_exc is not None:
        resp.json.side_effect = json_exc
    else:
        resp.json.return_value = json_data
    return resp


def _sample_tx_payload(txid: str, prev_txids: List[str] = None, confirmed: bool = True) -> Dict[str, Any]:
    prev_list = prev_txids or []
    vin = [
        {
            "txid": p_id,
            "vout": idx,
            "is_coinbase": False,
            "prevout": {"value": 50000, "scriptpubkey_address": "bc1qtestaddr", "scriptpubkey_type": "v0_p2wpkh"},
            "witness": ["304402"],
            "sequence": 4294967293,
        }
        for idx, p_id in enumerate(prev_list)
    ]
    if not vin:
        vin = [{"txid": "0" * 64, "vout": 4294967295, "is_coinbase": True, "prevout": None, "sequence": 4294967295}]
    status = {"confirmed": True, "block_height": 840000, "block_time": 1713571767} if confirmed else {"confirmed": False}
    return {
        "txid": txid,
        "version": 2,
        "locktime": 0,
        "size": 222,
        "weight": 561,
        "fee": 1200 if prev_list else 0,
        "vin": vin,
        "vout": [{"value": 48800, "scriptpubkey_address": "bc1qdest", "scriptpubkey_type": "v0_p2wpkh"}],
        "status": status,
    }


class BitcoinAPIClientTests(unittest.TestCase):
    def test_validate_txid_accepts_valid_64_hex_and_normalizes(self) -> None:
        raw = "  F4184FC596403B9D638783CF57ADFE4C75C605F6356FBC91338530E9831E9E16\n"
        cleaned = validate_txid(raw)
        self.assertEqual(cleaned, "f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16")
        self.assertEqual(len(cleaned), 64)

    def test_validate_txid_rejects_invalid_inputs_and_elliptic_ids(self) -> None:
        invalid_cases = [
            70023047,  # Elliptic int ID
            "70023047",  # Elliptic numeric string ID
            True,
            None,
            "",
            "   ",
            "abc123",
            "g" * 64,  # non-hex char
            "0" * 64,  # coinbase null reference
            "https://mempool.space/api/tx/" + TX_A,  # arbitrary URL injection
            TX_A + "/status",  # path traversal
            TX_A + "?foo=bar",
        ]
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidTxidError):
                    validate_txid(bad)

    def test_provider_allowlist_blocks_unapproved_hosts_and_http(self) -> None:
        with self.assertRaises(ValueError):
            BitcoinAPIClient(providers=("http://mempool.space/api",))
        with self.assertRaises(ValueError):
            BitcoinAPIClient(providers=("https://evil.example.com/api",))
        with self.assertRaises(ValueError):
            BitcoinAPIClient(providers=())

    def test_404_raises_transaction_not_found_without_retry(self) -> None:
        session = MagicMock()
        session.get.return_value = _mock_response(404, {})
        client = BitcoinAPIClient(session=session, sleep_fn=lambda _: None, max_retries=2)

        with self.assertRaises(TransactionNotFoundError):
            client.get_transaction(TX_A)
        self.assertEqual(session.get.call_count, 1)

    def test_429_retries_then_falls_back_to_blockstream(self) -> None:
        session = MagicMock()
        # Primary (mempool.space) returns 429 twice (max_retries=1), fallback (blockstream.info) succeeds
        session.get.side_effect = [
            _mock_response(429),
            _mock_response(429),
            _mock_response(200, _sample_tx_payload(TX_A)),
        ]
        sleeps: List[float] = []
        client = BitcoinAPIClient(
            session=session,
            max_retries=1,
            backoff_base_seconds=0.25,
            min_request_interval_seconds=0.0,
            sleep_fn=sleeps.append,
        )
        tx = client.get_transaction(TX_A)
        self.assertEqual(tx["txid"], TX_A)
        self.assertEqual(client.last_provider_used, "blockstream.info")
        self.assertEqual(session.get.call_count, 3)
        self.assertTrue(len(sleeps) >= 1)

    def test_429_across_all_providers_raises_rate_limit_error(self) -> None:
        session = MagicMock()
        session.get.return_value = _mock_response(429)
        client = BitcoinAPIClient(
            session=session,
            max_retries=1,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(RateLimitExceededError):
            client.get_transaction(TX_A)
        # 2 providers * (1 initial + 1 retry) = 4 bounded attempts, never infinite
        self.assertEqual(session.get.call_count, 4)

    def test_timeout_and_5xx_fallback_and_fail_cleanly(self) -> None:
        session = MagicMock()
        session.get.side_effect = [
            requests.Timeout("read timed out"),
            _mock_response(503),
            _mock_response(200, {"confirmed": True, "block_height": 170}),
        ]
        client = BitcoinAPIClient(
            session=session,
            max_retries=1,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        status = client.get_transaction_status(TX_A)
        self.assertTrue(status["confirmed"])
        self.assertEqual(client.last_provider_used, "blockstream.info")

        # Both providers fail with ConnectionError / 502
        session_fail = MagicMock()
        session_fail.get.side_effect = [
            requests.ConnectionError("dns failure"),
            _mock_response(502),
        ]
        client_fail = BitcoinAPIClient(
            session=session_fail,
            max_retries=0,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(UpstreamAPIError):
            client_fail.get_transaction(TX_A)

    def test_malformed_api_responses_rejected(self) -> None:
        session = MagicMock()
        # Wrong txid in response on primary, non-JSON on fallback
        session.get.side_effect = [
            _mock_response(200, {"txid": TX_B, "vin": [], "vout": []}),
            _mock_response(200, json_exc=ValueError("invalid json")),
        ]
        client = BitcoinAPIClient(
            session=session,
            max_retries=0,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(UpstreamAPIError):
            client.get_transaction(TX_A)

        # Malformed outspends (dict instead of list)
        session2 = MagicMock()
        session2.get.return_value = _mock_response(200, {"spent": True})
        client2 = BitcoinAPIClient(
            session=session2,
            max_retries=0,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )
        with self.assertRaises(UpstreamAPIError):
            client2.get_transaction_outspends(TX_A)

    def test_caching_confirmed_vs_unconfirmed_ttl(self) -> None:
        now = [100.0]
        session = MagicMock()
        session.get.side_effect = [
            _mock_response(200, _sample_tx_payload(TX_A, confirmed=True)),
            _mock_response(200, _sample_tx_payload(TX_B, confirmed=False)),
            _mock_response(200, _sample_tx_payload(TX_B, confirmed=True)),
        ]
        client = BitcoinAPIClient(
            session=session,
            confirmed_cache_ttl_seconds=3600.0,
            unconfirmed_cache_ttl_seconds=30.0,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
            clock_fn=lambda: now[0],
        )
        client.get_transaction(TX_A)
        client.get_transaction(TX_B)
        self.assertEqual(session.get.call_count, 2)

        # Advance 40s: confirmed TX_A still cached, unconfirmed TX_B expired
        now[0] += 40.0
        client.get_transaction(TX_A)
        client.get_transaction(TX_B)
        self.assertEqual(session.get.call_count, 3)

    def test_bounded_related_transactions_traversal_and_deduplication(self) -> None:
        def fake_get(url: str, **kwargs: Any) -> MagicMock:
            if url.endswith("/tx/{}".format(TX_A)):
                return _mock_response(200, _sample_tx_payload(TX_A, prev_txids=[TX_B, TX_C]))
            if url.endswith("/tx/{}/status".format(TX_A)):
                return _mock_response(200, {"confirmed": True, "block_height": 840000, "block_time": 1713571767})
            if url.endswith("/tx/{}/outspends".format(TX_A)):
                return _mock_response(200, [{"spent": True, "txid": TX_D, "vin": 0}])
            if url.endswith("/tx/{}".format(TX_B)):
                return _mock_response(200, _sample_tx_payload(TX_B, prev_txids=[]))
            if url.endswith("/tx/{}".format(TX_C)):
                return _mock_response(200, _sample_tx_payload(TX_C, prev_txids=[]))
            if url.endswith("/tx/{}".format(TX_D)):
                return _mock_response(200, _sample_tx_payload(TX_D, prev_txids=[TX_A]))
            return _mock_response(200, [])

        session = MagicMock()
        session.get.side_effect = fake_get
        client = BitcoinAPIClient(
            session=session,
            min_request_interval_seconds=0.0,
            sleep_fn=lambda _: None,
        )

        # Restrict max_nodes=2 -> center TX_A + 1 neighbor, marks is_incomplete=True
        res = client.get_related_transactions(TX_A, max_depth=1, max_nodes=2, max_api_requests=20)
        self.assertEqual(len(res["discovered_txids"]), 2)
        self.assertTrue(res["is_incomplete"])
        self.assertIn("max_nodes_reached", res["truncation_reasons"])


if __name__ == "__main__":
    unittest.main()
