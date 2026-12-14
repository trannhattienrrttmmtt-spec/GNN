from __future__ import annotations

import unittest

from bitcoin_feature_extractor import extract_observable_features
from bitcoin_graph_builder import build_utxo_graph
from bitcoin_transaction_parser import parse_transaction


TX_CENTER = "e" * 64
TX_PARENT = "f" * 64
TX_SPEND = "9" * 64


class BitcoinFeatureExtractorTests(unittest.TestCase):
    def test_complete_observable_features_and_strict_non_elliptic_naming(self) -> None:
        raw_tx = {
            "txid": TX_CENTER,
            "version": 2,
            "locktime": 0,
            "size": 225,
            "weight": 572,
            "fee": 1430,
            "vin": [
                {
                    "txid": TX_PARENT,
                    "vout": 1,
                    "is_coinbase": False,
                    "prevout": {"value": 80_000, "scriptpubkey_address": "bc1qin"},
                    "witness": ["304402"],
                }
            ],
            "vout": [
                {"value": 50_000, "scriptpubkey_address": "bc1qout1"},
                {"value": 28_570, "scriptpubkey_address": "bc1qout2"},
            ],
            "status": {"confirmed": True, "block_height": 820000, "block_time": 1702000000},
        }
        outspends = [{"spent": True, "txid": TX_SPEND, "vin": 0}, {"spent": False}]
        parsed = parse_transaction(raw_tx, raw_outspends=outspends)
        graph = build_utxo_graph(
            center_txid=TX_CENTER,
            raw_transactions={TX_CENTER: raw_tx},
            outspends_by_txid={TX_CENTER: outspends},
            max_nodes=10,
        )

        extracted = extract_observable_features(parsed, graph=graph)
        feats = extracted["features"]

        self.assertFalse(extracted["elliptic_compatible"])
        for key in feats:
            self.assertFalse(key.startswith("AF_feature_"), f"Forbidden Elliptic feature name: {key}")

        self.assertEqual(feats["number_of_inputs"], 1)
        self.assertEqual(feats["number_of_outputs"], 2)
        self.assertEqual(feats["fee_sats"], 1430)
        # vsize = ceil(572/4) = 143 -> fee_rate = 1430 / 143 = 10.0 sat/vB
        self.assertAlmostEqual(feats["fee_rate_sat_vb"], 10.0, places=4)
        self.assertEqual(feats["total_input_sats"], 80_000)
        self.assertEqual(feats["total_output_sats"], 78_570)
        self.assertEqual(feats["transaction_size"], 225)
        self.assertEqual(feats["transaction_weight"], 572)
        self.assertFalse(feats["is_coinbase"])
        self.assertTrue(feats["is_confirmed"])
        self.assertTrue(feats["has_segwit_witness"])
        self.assertEqual(feats["known_previous_transactions_count"], 1)
        self.assertEqual(feats["known_spending_transactions_count"], 1)
        self.assertEqual(feats["observed_graph_in_degree"], 1)
        self.assertEqual(feats["observed_graph_out_degree"], 1)
        self.assertEqual(extracted["missing_fields"], [])

    def test_missing_fields_remain_none_and_never_zero_imputed(self) -> None:
        # Missing prevout, missing weight/vsize, no outspends fetched, no graph passed
        raw_incomplete = {
            "txid": TX_CENTER,
            "version": 1,
            "locktime": 0,
            "vin": [{"txid": TX_PARENT, "vout": 0, "is_coinbase": False, "prevout": None}],
            "vout": [{"value": 25_000, "scriptpubkey_address": "1BoatSLRHtKNngkdXEeobR76b53LETtpyT"}],
            "status": {"confirmed": False},
        }
        parsed = parse_transaction(raw_incomplete, raw_outspends=None)
        extracted = extract_observable_features(parsed, graph=None)
        feats = extracted["features"]

        self.assertIsNone(feats["total_input_sats"])
        self.assertIsNone(feats["fee_sats"])
        self.assertIsNone(feats["fee_rate_sat_vb"])
        self.assertIsNone(feats["transaction_size"])
        self.assertIsNone(feats["transaction_weight"])
        self.assertIsNone(feats["known_spending_transactions_count"])
        self.assertIsNone(feats["observed_graph_in_degree"])
        self.assertIsNone(feats["observed_graph_out_degree"])

        for expected_missing in (
            "fee_sats",
            "fee_rate_sat_vb",
            "total_input_sats",
            "known_spending_transactions_count",
            "observed_graph_in_degree",
            "observed_graph_out_degree",
        ):
            self.assertIn(expected_missing, extracted["missing_fields"])


if __name__ == "__main__":
    unittest.main()
