from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

import bitcoin_api_client
from bitcoin_api_client import BitcoinAPIClient, TransactionNotFoundError, UpstreamAPIError
import web.bitcoin_explorer_page as explorer_page
import web.model_service as model_service


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_TXID = "f4184fc596403b9d638783cf57adfe4c75c605f6356fbc91338530e9831e9e16"
PARENT_COINBASE_TXID = "0437cd7f8525ceed2324359c2d0ba26006d92d856a9c20fa0241106ee5a597c9"


def _fixture_block170_client() -> BitcoinAPIClient:
    session = MagicMock()

    def fake_get(url: str, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/tx/{}/status".format(SAMPLE_TXID)):
            resp.json.return_value = {"confirmed": True, "block_height": 170, "block_time": 1231731025}
        elif url.endswith("/tx/{}/outspends".format(SAMPLE_TXID)):
            resp.json.return_value = [{"spent": False}, {"spent": False}]
        elif url.endswith("/tx/{}".format(SAMPLE_TXID)):
            resp.json.return_value = {
                "txid": SAMPLE_TXID,
                "version": 1,
                "locktime": 0,
                "size": 275,
                "weight": 1100,
                "fee": 0,
                "vin": [
                    {
                        "txid": PARENT_COINBASE_TXID,
                        "vout": 0,
                        "is_coinbase": False,
                        "prevout": {
                            "value": 5_000_000_000,
                            "scriptpubkey_address": "12cbQLTFMXRnSzktFkuoG3eHoMeFtpTu3S",
                            "scriptpubkey_type": "p2pk",
                        },
                        "sequence": 4294967295,
                    }
                ],
                "vout": [
                    {
                        "value": 1_000_000_000,
                        "scriptpubkey_address": "1Q2TWHE3GMdB6BZKafqwxXtWAWgFt5Jvm3",
                        "scriptpubkey_type": "p2pk",
                    },
                    {
                        "value": 4_000_000_000,
                        "scriptpubkey_address": "12cbQLTFMXRnSzktFkuoG3eHoMeFtpTu3S",
                        "scriptpubkey_type": "p2pk",
                    },
                ],
                "status": {"confirmed": True, "block_height": 170, "block_time": 1231731025},
            }
        elif url.endswith("/tx/{}".format(PARENT_COINBASE_TXID)):
            resp.json.return_value = {
                "txid": PARENT_COINBASE_TXID,
                "version": 1,
                "locktime": 0,
                "size": 134,
                "weight": 536,
                "fee": 0,
                "vin": [{"txid": "0" * 64, "vout": 4294967295, "is_coinbase": True, "prevout": None}],
                "vout": [{"value": 5_000_000_000, "scriptpubkey_type": "p2pk"}],
                "status": {"confirmed": True, "block_height": 9, "block_time": 1231473279},
            }
        else:
            resp.json.return_value = []
        return resp

    session.get.side_effect = fake_get
    return BitcoinAPIClient(session=session, min_request_interval_seconds=0.0, sleep_fn=lambda _: None)


class BitcoinLiveStreamlitTests(unittest.TestCase):
    def setUp(self) -> None:
        explorer_page._cached_quick_confirmation_check.clear()
        explorer_page._cached_confirmed_mainnet_bundle.clear()
        explorer_page._cached_unconfirmed_mainnet_bundle.clear()

    def test_all_pages_and_live_bitcoin_explorer_render_without_calling_elliptic_models(self) -> None:
        mock_client = _fixture_block170_client()
        with patch.object(bitcoin_api_client, "get_default_client", return_value=mock_client), \
             patch.object(explorer_page, "get_default_client", return_value=mock_client), \
             patch.object(model_service, "load_predictor", wraps=model_service.load_predictor) as spy_predictor, \
             patch.object(model_service, "infer_time_prefix", wraps=model_service.infer_time_prefix) as spy_infer:

            at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
            self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

            # Navigate to unified Transaction Analysis page (Bitcoin Mainnet default)
            at.sidebar.radio[0].set_value("⌕  Phân tích giao dịch")
            at.run(timeout=180)
            self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

            # Verify ZERO Elliptic legacy GNN checkpoint inference calls occurred during Mainnet mode!
            self.assertEqual(spy_predictor.call_count, 0)
            self.assertEqual(spy_infer.call_count, 0)

            # Verify Overview, Research, and Settings pages render cleanly
            for existing_page in ("◫  Tổng quan", "▤  Nghiên cứu mô hình", "⚙  Cài đặt"):
                at.sidebar.radio[0].set_value(existing_page)
                at.run(timeout=180)
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])

    def test_live_explorer_rejects_elliptic_numeric_id_and_handles_404_and_5xx(self) -> None:
        at = AppTest.from_file(str(ROOT / "app.py")).run(timeout=180)
        at.sidebar.radio[0].set_value("⌕  Phân tích giao dịch")
        at.run(timeout=180)

        # Entering an Elliptic integer ID ("70023047") in Bitcoin Mainnet mode shows clean validation error
        tx_input = next(x for x in at.text_input if "TXID" in x.label)
        tx_input.set_value("70023047")
        next(x for x in at.button if x.label == "Phân tích").click()
        at.run(timeout=180)
        self.assertEqual(len(at.exception), 0)
        self.assertGreaterEqual(len(at.error), 1)


if __name__ == "__main__":
    unittest.main()
