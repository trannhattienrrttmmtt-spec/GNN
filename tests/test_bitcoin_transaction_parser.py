from __future__ import annotations

from decimal import Decimal
import unittest

from bitcoin_transaction_parser import (
    TransactionParseError,
    btc_to_sats,
    format_btc_display,
    parse_transaction,
    sats_to_btc,
)


TX_MAIN = "1" * 64
TX_PREV_1 = "2" * 64
TX_PREV_2 = "3" * 64
TX_SPEND_1 = "4" * 64


class BitcoinTransactionParserTests(unittest.TestCase):
    def test_btc_satoshi_exact_conversions(self) -> None:
        self.assertEqual(sats_to_btc(0), Decimal("0.00000000"))
        self.assertEqual(sats_to_btc(1), Decimal("0.00000001"))
        self.assertEqual(sats_to_btc(100_000_000), Decimal("1.00000000"))
        self.assertEqual(sats_to_btc(1_000_000_000_000), Decimal("10000.00000000"))
        self.assertIsNone(sats_to_btc(None))

        self.assertEqual(btc_to_sats("0.00000001"), 1)
        self.assertEqual(btc_to_sats(Decimal("21000000")), 2_100_000_000_000_000)
        self.assertEqual(format_btc_display(123456789), "1.23456789 BTC")

        with self.assertRaises(TransactionParseError):
            btc_to_sats("0.000000001")  # Sub-satoshi precision rejected
        with self.assertRaises(TransactionParseError):
            sats_to_btc(1.5)  # Non-integer satoshis rejected  # type: ignore[arg-type]

    def test_parse_multi_input_multi_output_confirmed_transaction(self) -> None:
        raw_tx = {
            "txid": TX_MAIN,
            "version": 2,
            "locktime": 840000,
            "size": 370,
            "weight": 825,
            "fee": 2500,
            "vin": [
                {
                    "txid": TX_PREV_1,
                    "vout": 0,
                    "is_coinbase": False,
                    "prevout": {
                        "value": 100_000_000,
                        "scriptpubkey_address": "bc1qinput1",
                        "scriptpubkey_type": "v0_p2wpkh",
                    },
                    "witness": ["304402", "02abcd"],
                    "sequence": 4294967293,
                },
                {
                    "txid": TX_PREV_2,
                    "vout": 2,
                    "is_coinbase": False,
                    "prevout": {
                        "value": 50_000_000,
                        "scriptpubkey_address": "bc1qinput2",
                        "scriptpubkey_type": "v0_p2wpkh",
                    },
                    "witness": ["304502", "03ef01"],
                    "sequence": 4294967293,
                },
            ],
            "vout": [
                {
                    "value": 120_000_000,
                    "scriptpubkey_address": "bc1qrecipient",
                    "scriptpubkey_type": "v0_p2wpkh",
                },
                {
                    "value": 29_997_500,
                    "scriptpubkey_address": "bc1qchange",
                    "scriptpubkey_type": "v0_p2wpkh",
                },
                {
                    "value": 0,
                    "scriptpubkey_type": "op_return",
                },
            ],
            "status": {
                "confirmed": True,
                "block_height": 840001,
                "block_time": 1713572000,
            },
        }
        raw_outspends = [
            {"spent": True, "txid": TX_SPEND_1, "vin": 1},
            {"spent": False},
            {"spent": False},
        ]

        parsed = parse_transaction(raw_tx, raw_outspends=raw_outspends)
        self.assertEqual(parsed["txid"], TX_MAIN)
        self.assertTrue(parsed["is_confirmed"])
        self.assertEqual(parsed["block_height"], 840001)
        self.assertIsNotNone(parsed["block_time_utc"])
        self.assertFalse(parsed["is_coinbase"])
        self.assertEqual(parsed["input_count"], 2)
        self.assertEqual(parsed["output_count"], 3)
        self.assertEqual(parsed["total_input_sats"], 150_000_000)
        self.assertEqual(parsed["total_output_sats"], 149_997_500)
        self.assertEqual(parsed["fee_sats"], 2500)
        self.assertEqual(parsed["total_input_btc"], Decimal("1.50000000"))
        self.assertEqual(parsed["total_output_btc"], Decimal("1.49997500"))
        self.assertEqual(parsed["fee_btc"], Decimal("0.00002500"))
        # ceil(825 / 4) = 207 vB
        self.assertEqual(parsed["vsize"], 207)
        # OP_RETURN output has None address, not fake string
        self.assertIsNone(parsed["output_references"][2]["address"])
        self.assertTrue(parsed["output_references"][2]["is_op_return"])
        self.assertEqual(parsed["output_references"][0]["spending_txid"], TX_SPEND_1)

    def test_coinbase_transaction_handles_missing_prevout_validly(self) -> None:
        raw_coinbase = {
            "txid": "b1fea52486ce0c62bb442b530a3f0132b826c74e473d1f2c220bfa78111c5082",
            "version": 1,
            "locktime": 0,
            "size": 134,
            "weight": 536,
            "fee": 0,
            "vin": [
                {
                    "txid": "0" * 64,
                    "vout": 4294967295,
                    "prevout": None,
                    "is_coinbase": True,
                    "sequence": 4294967295,
                }
            ],
            "vout": [
                {
                    "value": 5_000_000_000,
                    "scriptpubkey_type": "p2pk",
                    # P2PK in early blocks may omit scriptpubkey_address
                }
            ],
            "status": {"confirmed": True, "block_height": 170, "block_time": 1231731025},
        }
        parsed = parse_transaction(raw_coinbase)
        self.assertTrue(parsed["is_coinbase"])
        self.assertIsNone(parsed["total_input_sats"])
        self.assertIsNone(parsed["total_input_btc"])
        self.assertEqual(parsed["total_output_sats"], 5_000_000_000)
        self.assertEqual(parsed["total_output_btc"], Decimal("50.00000000"))
        self.assertIsNone(parsed["input_references"][0]["prev_txid"])
        self.assertIsNone(parsed["output_references"][0]["address"])

    def test_unconfirmed_transaction_never_fabricates_block_height_or_time(self) -> None:
        raw_unconfirmed = {
            "txid": TX_MAIN,
            "version": 2,
            "locktime": 0,
            "size": 191,
            "weight": 439,
            "fee": 800,
            "vin": [
                {
                    "txid": TX_PREV_1,
                    "vout": 1,
                    "is_coinbase": False,
                    "prevout": {"value": 20_000, "scriptpubkey_address": "bc1qa"},
                }
            ],
            "vout": [{"value": 19_200, "scriptpubkey_address": "bc1qb"}],
            # Even if malformed upstream tried to attach stale fields when confirmed=False, parser strips them
            "status": {"confirmed": False, "block_height": 999999, "block_time": 1700000000},
        }
        parsed = parse_transaction(raw_unconfirmed)
        self.assertFalse(parsed["is_confirmed"])
        self.assertEqual(parsed["confirmation_status"], "Unconfirmed")
        self.assertIsNone(parsed["block_height"])
        self.assertIsNone(parsed["block_time"])
        self.assertIsNone(parsed["block_time_utc"])

    def test_missing_prevout_does_not_compute_false_total_input_or_fee(self) -> None:
        raw_partial = {
            "txid": TX_MAIN,
            "version": 2,
            "locktime": 0,
            "size": 250,
            "weight": 1000,
            "vin": [
                {
                    "txid": TX_PREV_1,
                    "vout": 0,
                    "is_coinbase": False,
                    "prevout": {"value": 40_000, "scriptpubkey_address": "bc1qa"},
                },
                {
                    "txid": TX_PREV_2,
                    "vout": 1,
                    "is_coinbase": False,
                    "prevout": None,  # Missing prevout on 2nd input!
                },
            ],
            "vout": [{"value": 60_000, "scriptpubkey_address": "bc1qb"}],
            "status": {"confirmed": True, "block_height": 700000, "block_time": 1630000000},
        }
        parsed = parse_transaction(raw_partial)
        self.assertFalse(parsed["all_prevouts_available"])
        self.assertIsNone(parsed["total_input_sats"])
        self.assertIsNone(parsed["total_input_btc"])
        self.assertIsNone(parsed["fee_sats"])
        self.assertIsNone(parsed["fee_btc"])


if __name__ == "__main__":
    unittest.main()
