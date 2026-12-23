"""Unit tests for leakage-free embedding fine-tuning dataset & hard-negative mining (Phase 2A)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from embedding_finetune_data import (
    QuestionCache,
    collect_eval_exclusions,
    compute_teacher_margin,
    generate_training_questions,
    is_eligible_training_chunk,
    mine_hard_negative,
    split_by_document,
    stratified_sample_chunks,
)

ROOT = Path(__file__).resolve().parents[1]


class EmbeddingFinetuneDataTests(unittest.TestCase):
    def test_collect_eval_exclusions_blocks_evidence_and_neighbor_pages(self) -> None:
        excluded = collect_eval_exclusions(ROOT / "evaluation", neighbor_window=1)
        self.assertGreater(len(excluded), 100)
        # CS2100 direct-mapped cache p.28 is in course_benchmark_v2 & mcp_crag_v1 -> pages 27, 28, 29 excluded
        key_base = "y1s2/cs2100/lecture slides/lect22_cache1_full.pdf"
        for pg in (27, 28, 29):
            self.assertIn((key_base, pg), excluded)

        chunk_on_eval = {
            "course": "CS2100",
            "relative_path": "Y1S2/CS2100/Lecture Slides/Lect22_Cache1_full.pdf",
            "unit_number": 28,
            "labels": "lecture",
            "text": "A direct-mapped cache hit requires that the valid bit is true and the stored tag matches the memory address tag. " * 3,
        }
        self.assertFalse(is_eligible_training_chunk(chunk_on_eval, excluded))

        chunk_safe = {**chunk_on_eval, "unit_number": 55}
        self.assertTrue(is_eligible_training_chunk(chunk_safe, excluded))

    def test_stratified_sampling_balances_courses_and_caps_per_doc(self) -> None:
        chunks = []
        for i in range(1, 21):
            chunks.append({
                "chunk_id": f"c1-{i}",
                "course": "CS2100 (LabTA)" if i % 2 == 0 else "CS2100",
                "relative_path": "Y1S2/CS2100/BigDeck.pdf",
                "unit_number": i,
                "labels": "lecture",
                "text": (
                    f"Substantive computer organization explanation number {i} covering pipeline stages, "
                    "data and control hazards, forwarding paths, direct-mapped cache indexing, valid bits, "
                    "and memory hierarchy tradeoffs in MIPS processor architecture."
                ),
            })
            chunks.append({
                "chunk_id": f"c2-{i}",
                "course": "CS2105",
                "relative_path": f"Y2S1/CS2105/Lec{i % 4}.pdf",
                "unit_number": i,
                "labels": "lecture",
                "text": (
                    f"Substantive computer networking explanation number {i} covering reliable data transfer, "
                    "TCP congestion control, additive increase multiplicative decrease, DNS caching hierarchies, "
                    "and socket programming over transport protocols."
                ),
            })

        sampled = stratified_sample_chunks(
            chunks, set(), total_chunks=12, max_per_doc=3, seed=42, target_courses=("CS2100", "CS2105")
        )
        cs2100_n = sum(1 for c in sampled if c["relative_path"] == "Y1S2/CS2100/BigDeck.pdf")
        self.assertLessEqual(cs2100_n, 3, "Per-doc cap must prevent one PDF from dominating")
        self.assertGreaterEqual(len(sampled), 10)

    def test_generate_questions_and_sqlite_cache_roundtrip(self) -> None:
        chunk = {
            "chunk_id": "abc123",
            "course": "CS2105",
            "text": "TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish a reliable full-duplex connection.",
        }
        fake_resp = json.dumps({
            "questions": [
                "How does TCP establish a reliable connection using a three-way handshake?",
                "What three control flags are exchanged during TCP connection setup?",
            ]
        })
        qs = generate_training_questions(chunk, num_questions=2, chat_fn=lambda _b: fake_resp)
        self.assertEqual(len(qs), 2)
        self.assertIn("three-way handshake", qs[0])

        with tempfile.TemporaryDirectory() as tmp:
            cache = QuestionCache(Path(tmp) / "qcache.sqlite")
            try:
                self.assertIsNone(cache.get("abc123", "qwen2.5:7b", 2))
                cache.put("abc123", "qwen2.5:7b", 2, qs)
                self.assertEqual(cache.get("abc123", "qwen2.5:7b", 2), qs)
            finally:
                cache.close()

    def test_hard_negative_mining_filters_false_negatives_and_adjacent_pages(self) -> None:
        pos = {
            "chunk_id": "pos-1",
            "relative_path": "Y1S2/CS2100/Cache.pdf",
            "unit_number": 28,
            "text": "A direct-mapped cache hit occurs when the valid bit is 1 and the stored tag matches the address tag.",
        }
        candidates = [
            # Adjacent page (p.29) -> must be skipped
            {"chunk_id": "adj-1", "relative_path": "Y1S2/CS2100/Cache.pdf", "unit_number": 29, "score": 0.88,
             "text": "Adjacent page discussing cache hit latency and tag comparison hardware details in MIPS."},
            # False negative (another deck that actually answers the question: CE score = +6.2) -> must be skipped
            {"chunk_id": "fn-1", "relative_path": "Y1S2/CS2100/Recitation.pdf", "unit_number": 5, "score": 0.86,
             "text": "Cache hit condition: check valid bit equals one and compare cache tag with memory address tag."},
            # True hard negative (same course, high bi-score 0.82, negative CE score -3.4) -> MUST BE PICKED
            {"chunk_id": "hn-1", "relative_path": "Y1S2/CS2100/Cache.pdf", "unit_number": 45, "score": 0.82,
             "text": "On a write-back cache miss, a dirty block must first be written back to main memory before replacement."},
        ]

        class _FakeCE:
            def rerank(self, _q, docs):
                return iter([6.2 if "Cache hit condition" in d else -3.4 for d in docs])

        picked = mine_hard_negative("What conditions must hold for a cache hit?", pos, candidates, reranker=_FakeCE())
        self.assertIsNotNone(picked)
        self.assertEqual(picked["chunk_id"], "hn-1")
        self.assertEqual(picked["ce_score"], -3.4)

    def test_split_by_document_guarantees_zero_document_overlap(self) -> None:
        examples = [
            {"query": f"q{i}", "positive": "p", "positive_path": f"Y2S1/CS2105/Doc{i % 10}.pdf"}
            for i in range(40)
        ]
        train, val = split_by_document(examples, val_ratio=0.20, seed=42)
        train_docs = {r["positive_path"] for r in train}
        val_docs = {r["positive_path"] for r in val}
        self.assertTrue(train_docs and val_docs)
        self.assertEqual(train_docs & val_docs, set(), "Train and validation must share zero documents")

    def test_trainer_dataset_and_ir_evaluator_builders(self) -> None:
        import sys
        builders_dir = str(ROOT / "scripts" / "builders")
        if builders_dir not in sys.path:
            sys.path.insert(0, builders_dir)
        from finetune_bge_small import build_hf_datasets, build_ir_evaluator

        sample_rows = [
            {
                "query": "What conditions must hold for a direct-mapped cache hit?",
                "positive": "A cache hit requires valid bit = 1 and tag match.",
                "positive_chunk_id": "p1",
                "negative": "Write-back caches flush dirty blocks on eviction.",
            },
            {
                "query": "How does TCP establish a connection?",
                "positive": "TCP uses a three-way SYN, SYN-ACK, ACK handshake.",
                "positive_chunk_id": "p2",
                "negative": None,
            },
        ]
        ds_map = build_hf_datasets(sample_rows)
        self.assertIn("triplets", ds_map)
        self.assertIn("pairs", ds_map)
        self.assertTrue(ds_map["triplets"][0]["anchor"].startswith("Represent this sentence"))
        self.assertEqual(len(ds_map["triplets"]), 1)
        self.assertEqual(len(ds_map["pairs"]), 1)

        evaluator = build_ir_evaluator(sample_rows, name="unit_val")
        self.assertEqual(len(evaluator.queries), 2)
        self.assertEqual(len(evaluator.corpus), 3)  # 2 positives + 1 hard negative

    def test_freeze_bottom_transformer_layers_and_wise_ft_interpolation(self) -> None:
        import sys
        import torch
        import torch.nn as nn

        builders_dir = str(ROOT / "scripts" / "builders")
        if builders_dir not in sys.path:
            sys.path.insert(0, builders_dir)
        from finetune_bge_small import freeze_bottom_transformer_layers
        from merge_wise_ft import interpolate_state_dicts

        class _FakeEncoder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = nn.ModuleList([nn.Linear(4, 4) for _ in range(12)])

        class _FakeAutoModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embeddings = nn.Embedding(10, 4)
                self.encoder = _FakeEncoder()

        class _FakeSTModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.auto_model = _FakeAutoModel()

        fake_st = nn.Sequential(_FakeSTModule())
        trainable, total = freeze_bottom_transformer_layers(fake_st, num_layers=9)
        self.assertGreater(total, trainable)
        # Embeddings + layers 0..8 frozen; layers 9..11 trainable (3 * (4*4 + 4) = 60 params)
        self.assertEqual(trainable, 3 * (4 * 4 + 4))
        self.assertFalse(fake_st[0].auto_model.embeddings.weight.requires_grad)
        self.assertFalse(fake_st[0].auto_model.encoder.layer[8].weight.requires_grad)
        self.assertTrue(fake_st[0].auto_model.encoder.layer[9].weight.requires_grad)

        # WiSE-FT interpolation: (1 - alpha) * base + alpha * ft; integer buffers unchanged
        base_sd = {"w": torch.tensor([1.0, 2.0]), "pos_ids": torch.tensor([0, 1, 2], dtype=torch.long)}
        ft_sd = {"w": torch.tensor([3.0, 6.0]), "pos_ids": torch.tensor([9, 9, 9], dtype=torch.long)}
        merged = interpolate_state_dicts(base_sd, ft_sd, alpha=0.25)
        self.assertTrue(torch.allclose(merged["w"], torch.tensor([1.5, 3.0])))
        self.assertTrue(torch.equal(merged["pos_ids"], torch.tensor([0, 1, 2], dtype=torch.long)))
        with self.assertRaises(ValueError):
            interpolate_state_dicts(base_sd, ft_sd, alpha=1.5)

    def test_diverse_query_style_and_teacher_margin_distillation(self) -> None:
        chunk = {
            "chunk_id": "div1",
            "course": "CS2105",
            "text": "Go-Back-N retransmits all unacknowledged packets on timeout whereas Selective Repeat buffers out-of-order packets.",
        }
        seen_bodies = []

        def fake_chat(body):
            seen_bodies.append(body)
            return json.dumps({
                "questions": [
                    "How do Go-Back-N and Selective Repeat handle packet loss?",
                    "Why does Selective Repeat require receiver-side buffering compared to Go-Back-N?",
                ]
            })

        qs = generate_training_questions(chunk, num_questions=2, query_style="diverse", chat_fn=fake_chat)
        self.assertEqual(len(qs), 2)
        self.assertEqual(seen_bodies[0]["options"]["temperature"], 0.35)
        self.assertIn("SHORT, natural student search", seen_bodies[0]["messages"][1]["content"])

        class _FakeCE:
            def rerank(self, _q, docs):
                return iter([7.4 for _ in docs])

        pos_ce, margin = compute_teacher_margin(qs[0], chunk["text"], -2.1, _FakeCE())
        self.assertEqual(pos_ce, 7.4)
        self.assertEqual(margin, 9.5)

        import sys
        builders_dir = str(ROOT / "scripts" / "builders")
        if builders_dir not in sys.path:
            sys.path.insert(0, builders_dir)
        from finetune_bge_small import build_margin_mse_dataset

        ds = build_margin_mse_dataset([
            {"query": qs[0], "positive": chunk["text"], "negative": "DNS caches records.", "teacher_margin": 9.5},
            {"query": qs[1], "positive": chunk["text"], "negative": None, "teacher_margin": None},
        ])
        self.assertEqual(len(ds), 1)
        self.assertAlmostEqual(ds[0]["label"], 9.5)
        self.assertTrue(ds[0]["anchor"].startswith("Represent this sentence"))

    def test_lora_adapters_freeze_base_and_merge_identically(self) -> None:
        import sys
        import torch
        import torch.nn as nn

        builders_dir = str(ROOT / "scripts" / "builders")
        if builders_dir not in sys.path:
            sys.path.insert(0, builders_dir)
        from finetune_bge_small import apply_lora_adapters, merge_lora_adapters

        class _TinyAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.query = nn.Linear(32, 32)
                self.key = nn.Linear(32, 32)
                self.value = nn.Linear(32, 32)

            def forward(self, x):
                return self.query(x) + self.key(x) + self.value(x)

        class _TinyAutoModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = type("Cfg", (), {"is_encoder_decoder": False, "get": lambda self, k, d=None: d})()
                self.attn = _TinyAttn()

            def forward(self, input_ids=None, **_kwargs):
                return self.attn(input_ids)

        class _FakeSTModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.auto_model = _TinyAutoModel()

        fake_st = nn.Sequential(_FakeSTModule())
        x = torch.randn(2, 32)
        with torch.no_grad():
            y_base = fake_st[0].auto_model(x).clone()

        trainable, total = apply_lora_adapters(fake_st, r=4, alpha=8, dropout=0.0)
        # 3 linear layers * (4*32 + 32*4) = 768 trainable LoRA params; W0 frozen
        self.assertEqual(trainable, 3 * (4 * 32 + 32 * 4))
        self.assertLess(trainable, total)

        # At step 0 (B = 0), LoRA output equals exact pre-trained base output
        with torch.no_grad():
            y_step0 = fake_st[0].auto_model(x)
        self.assertTrue(torch.allclose(y_base, y_step0, atol=1e-6))

        # Perturb LoRA B weights, then verify merge_and_unload preserves exact output
        for name, p in fake_st.named_parameters():
            if "lora_B" in name:
                p.data.fill_(0.05)
        with torch.no_grad():
            y_adapted = fake_st[0].auto_model(x).clone()
        self.assertFalse(torch.allclose(y_base, y_adapted))

        merge_lora_adapters(fake_st)
        with torch.no_grad():
            y_merged = fake_st[0].auto_model(x)
        self.assertTrue(torch.allclose(y_adapted, y_merged, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
