from __future__ import annotations

import unittest

from bitcoin_graph_builder import build_utxo_graph, build_utxo_plotly_figure


TX_PARENT = "a" * 64
TX_CENTER = "b" * 64
TX_CHILD = "c" * 64
TX_SAME_ADDR_UNLINKED = "d" * 64


def _make_tx(txid: str, inputs: list, outputs: list) -> dict:
    return {
        "txid": txid,
        "version": 2,
        "locktime": 0,
        "size": 220,
        "weight": 600,
        "fee": 1000,
        "vin": inputs,
        "vout": outputs,
        "status": {"confirmed": True, "block_height": 800000, "block_time": 1700000000},
    }


class BitcoinGraphBuilderTests(unittest.TestCase):
    def test_utxo_direction_and_duplicate_outpoint_deduplication(self) -> None:
        # TX_PARENT creates vout 0 -> TX_CENTER spends TX_PARENT:0
        # TX_CENTER creates vout 1 -> TX_CHILD spends TX_CENTER:1
        tx_parent = _make_tx(
            TX_PARENT,
            inputs=[{"txid": "0" * 64, "vout": 4294967295, "is_coinbase": True, "prevout": None}],
            outputs=[{"value": 100_000, "scriptpubkey_address": "bc1qshared"}],
        )
        tx_center = _make_tx(
            TX_CENTER,
            inputs=[
                {
                    "txid": TX_PARENT,
                    "vout": 0,
                    "is_coinbase": False,
                    "prevout": {"value": 100_000, "scriptpubkey_address": "bc1qshared"},
                }
            ],
            outputs=[
                {"value": 40_000, "scriptpubkey_address": "bc1qkeep"},
                {"value": 59_000, "scriptpubkey_address": "bc1qpass"},
            ],
        )
        tx_child = _make_tx(
            TX_CHILD,
            inputs=[
                {
                    "txid": TX_CENTER,
                    "vout": 1,
                    "is_coinbase": False,
                    "prevout": {"value": 59_000, "scriptpubkey_address": "bc1qpass"},
                }
            ],
            outputs=[{"value": 58_000, "scriptpubkey_address": "bc1qfinal"}],
        )
        outspends = {
            TX_PARENT: [{"spent": True, "txid": TX_CENTER, "vin": 0}],
            TX_CENTER: [{"spent": False}, {"spent": True, "txid": TX_CHILD, "vin": 0}],
        }

        graph = build_utxo_graph(
            center_txid=TX_CENTER,
            raw_transactions={TX_PARENT: tx_parent, TX_CENTER: tx_center, TX_CHILD: tx_child},
            outspends_by_txid=outspends,
            max_nodes=20,
        )

        # Verify direction: TX_PARENT -> TX_CENTER -> TX_CHILD (never reversed)
        self.assertTrue(graph.has_edge(TX_PARENT, TX_CENTER))
        self.assertFalse(graph.has_edge(TX_CENTER, TX_PARENT))
        self.assertTrue(graph.has_edge(TX_CENTER, TX_CHILD))
        self.assertFalse(graph.has_edge(TX_CHILD, TX_CENTER))

        # Even though TX_PARENT->TX_CENTER was evidenced by both vin_prevout and outspend, it is deduplicated to 1 edge!
        self.assertEqual(graph.number_of_edges(TX_PARENT, TX_CENTER), 1)
        edge_data = graph.edges[TX_PARENT, TX_CENTER, 0]
        self.assertEqual(edge_data["spent_vout_index"], 0)
        self.assertEqual(edge_data["value_sats"], 100_000)
        self.assertEqual(edge_data["evidence_type"], "outspend+vin_prevout")

    def test_multiple_outputs_between_same_pair_preserved_as_multi_edges(self) -> None:
        # TX_PARENT has two outputs (vout 0 and vout 2) BOTH spent by TX_CENTER
        tx_center = _make_tx(
            TX_CENTER,
            inputs=[
                {"txid": TX_PARENT, "vout": 0, "is_coinbase": False, "prevout": {"value": 30_000}},
                {"txid": TX_PARENT, "vout": 2, "is_coinbase": False, "prevout": {"value": 70_000}},
            ],
            outputs=[{"value": 99_000, "scriptpubkey_address": "bc1qdest"}],
        )
        graph = build_utxo_graph(
            center_txid=TX_CENTER,
            raw_transactions={TX_CENTER: tx_center},
            outspends_by_txid={TX_CENTER: [{"spent": False}]},
            max_nodes=10,
        )
        self.assertEqual(graph.number_of_edges(TX_PARENT, TX_CENTER), 2)
        self.assertIn(0, graph[TX_PARENT][TX_CENTER])
        self.assertIn(2, graph[TX_PARENT][TX_CENTER])
        self.assertEqual(graph.edges[TX_PARENT, TX_CENTER, 0]["value_sats"], 30_000)
        self.assertEqual(graph.edges[TX_PARENT, TX_CENTER, 2]["value_sats"], 70_000)

        fig = build_utxo_plotly_figure(graph, TX_CENTER)
        self.assertGreaterEqual(len(fig.data), 2)

    def test_shared_address_without_utxo_spend_never_creates_edge(self) -> None:
        # TX_CENTER and TX_SAME_ADDR_UNLINKED both send to "bc1qsameaddress", but share NO UTXO link
        tx_center = _make_tx(
            TX_CENTER,
            inputs=[{"txid": "0" * 64, "vout": 4294967295, "is_coinbase": True, "prevout": None}],
            outputs=[{"value": 50_000, "scriptpubkey_address": "bc1qsameaddress"}],
        )
        tx_unlinked = _make_tx(
            TX_SAME_ADDR_UNLINKED,
            inputs=[{"txid": "0" * 64, "vout": 4294967295, "is_coinbase": True, "prevout": None}],
            outputs=[{"value": 50_000, "scriptpubkey_address": "bc1qsameaddress"}],
        )
        graph = build_utxo_graph(
            center_txid=TX_CENTER,
            raw_transactions={TX_CENTER: tx_center, TX_SAME_ADDR_UNLINKED: tx_unlinked},
            outspends_by_txid={TX_CENTER: [{"spent": False}]},
            max_nodes=20,
        )
        self.assertFalse(graph.has_edge(TX_CENTER, TX_SAME_ADDR_UNLINKED))
        self.assertFalse(graph.has_edge(TX_SAME_ADDR_UNLINKED, TX_CENTER))
        self.assertNotIn(TX_SAME_ADDR_UNLINKED, graph.nodes)

    def test_bounded_node_limit_marks_graph_incomplete(self) -> None:
        inputs = [
            {
                "txid": "{:064x}".format(i + 1),
                "vout": 0,
                "is_coinbase": False,
                "prevout": {"value": 10_000},
            }
            for i in range(12)
        ]
        tx_center = _make_tx(TX_CENTER, inputs=inputs, outputs=[{"value": 110_000}])
        graph = build_utxo_graph(
            center_txid=TX_CENTER,
            raw_transactions={TX_CENTER: tx_center},
            outspends_by_txid={TX_CENTER: [{"spent": False}]},
            max_nodes=5,
        )
        self.assertEqual(graph.number_of_nodes(), 5)
        self.assertTrue(graph.graph["is_incomplete"])
        self.assertIn("max_nodes_reached", graph.graph["incomplete_reasons"])
        self.assertIn("Đồ thị chưa đầy đủ", graph.graph["incomplete_notice"])


if __name__ == "__main__":
    unittest.main()
