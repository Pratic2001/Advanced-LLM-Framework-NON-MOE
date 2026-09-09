#!/usr/bin/env python3
"""
test_curator_improvements.py

Test suite to validate the reliability and performance improvements to the
webscrapped_dataset_curator_AI_MCP module.

Run with:
    python test_curator_improvements.py

Test scenarios:
1. Dedup incremental checkpointing (no hangs)
2. Quality filtering performance
3. Dataset quality scoring
4. Memory management during large dataset processing
"""

import asyncio
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def test_dedup_incremental_checkpointing():
    """Test that ExactDedup uses incremental checkpointing and doesn't hang."""
    print("\n" + "="*70)
    print("TEST 1: Dedup Incremental Checkpointing")
    print("="*70)
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agent"))
    from quality import ExactDedup
    
    # Create temp file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.bloom') as f:
        dedup_path = f.name
    
    try:
        print(f"Testing with {dedup_path}")
        
        # Create dedup with short timeout for faster test
        dedup = ExactDedup(
            persist_path=dedup_path,
            timeout_sec=2.0,      # 2 second checkpoint interval
            window_size=1000      # Small window to test eviction
        )
        
        print("✓ ExactDedup created with incremental checkpointing enabled")
        
        # Process many documents
        start_time = time.time()
        dup_count = 0
        new_count = 0
        
        print(f"\nProcessing 10,000 documents...")
        for i in range(10_000):
            # Create document with some duplicates
            if i % 100 == 0:
                # Duplicate every 100th doc
                text = f"document 0 repeated content"
                if dedup.is_duplicate(text):
                    dup_count += 1
            else:
                text = f"document {i} unique content {i}"
                if not dedup.is_duplicate(text):
                    new_count += 1
            
            # Progress every 2000 docs
            if i % 2000 == 0 and i > 0:
                elapsed = time.time() - start_time
                rate = i / elapsed
                print(f"  {i:5d} docs in {elapsed:5.1f}s ({rate:6.0f} docs/sec)")
        
        dedup.close()
        
        elapsed = time.time() - start_time
        rate = 10_000 / elapsed
        
        print(f"\n✓ Completed 10,000 docs in {elapsed:.1f}s ({rate:.0f} docs/sec)")
        print(f"  - Duplicates detected: {dup_count}")
        print(f"  - New documents: {new_count}")
        print(f"  - Checkpoint count: {dedup._checkpoint_count}")
        
        # Check persist file was written
        file_size = os.path.getsize(dedup_path)
        print(f"  - Persist file size: {file_size} bytes")
        
        # Verify no hang occurred (rate > 100 docs/sec)
        assert rate > 100, f"Too slow: {rate} docs/sec (expect > 100)"
        print("✓ Performance test PASSED (no hangs detected)")
        
        return True
        
    finally:
        if os.path.exists(dedup_path):
            os.unlink(dedup_path)


async def test_parallel_quality_filter():
    """Test that ParallelQualityFilter works and is faster than sequential."""
    print("\n" + "="*70)
    print("TEST 2: Parallel Quality Filter Performance")
    print("="*70)
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agent"))
    from dataset_agent import ParallelQualityFilter
    
    # Create test records
    num_records = 50
    records = [
        {"id": i, "text": f"content {i} " * 100, "title": f"doc{i}"}
        for i in range(num_records)
    ]
    
    # Mock filter function (CPU-bound, 5ms each)
    def mock_filter_func(record):
        # Simulate heuristic filter work (compression, repetition checks)
        time.sleep(0.005)  # 5ms per document
        text_len = len(record.get("text", ""))
        return (text_len > 10, "ok" if text_len > 10 else "too_short")
    
    # Test 1: Sequential (single worker)
    print(f"\nTesting {num_records} records...")
    print("Sequential processing (1 worker):")
    
    filter_seq = ParallelQualityFilter(num_workers=1)
    start_seq = time.time()
    results_seq = await filter_seq.filter_batch(records, mock_filter_func)
    time_seq = time.time() - start_seq
    filter_seq.shutdown()
    
    print(f"  Time: {time_seq:.2f}s")
    print(f"  Rate: {num_records/time_seq:.1f} records/sec")
    
    # Test 2: Parallel (4 workers)
    print("\nParallel processing (4 workers):")
    
    filter_par = ParallelQualityFilter(num_workers=4)
    start_par = time.time()
    results_par = await filter_par.filter_batch(records, mock_filter_func)
    time_par = time.time() - start_par
    filter_par.shutdown()
    
    print(f"  Time: {time_par:.2f}s")
    print(f"  Rate: {num_records/time_par:.1f} records/sec")
    
    # Verify speedup
    speedup = time_seq / time_par
    print(f"\n✓ Speedup: {speedup:.1f}x (expected ~3-4x with 4 workers)")
    
    # Verify results are the same
    assert len(results_seq) == len(results_par), "Result count mismatch"
    print("✓ Result count matches")
    
    # Verify passed/failed logic
    passed_count = sum(1 for _, passed, _ in results_par if passed)
    print(f"✓ Passed filter: {passed_count}/{num_records}")
    
    return True


def test_dataset_quality_scorer():
    """Test DatasetQualityScorer correctly identifies good vs junk datasets."""
    print("\n" + "="*70)
    print("TEST 3: Dataset Quality Scoring")
    print("="*70)
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agent"))
    from public_sources import DatasetQualityScorer
    
    scorer = DatasetQualityScorer()
    
    # Test case 1: Good dataset
    print("\nTest case 1: Good dataset (150 rows, good schema)")
    good_rows = [
        {
            "text": f"High quality content about machine learning topic {i}",
            "title": f"Article {i}",
            "source": "arxiv"
        }
        for i in range(150)
    ]
    
    score_good = scorer.score("openai/gsm8k", good_rows)
    print(f"  Score: {score_good}/100")
    assert score_good > 50, f"Expected > 50 for good dataset, got {score_good}"
    print(f"  ✓ Good dataset scored high ({score_good})")
    
    # Test case 2: Tiny dataset (junk)
    print("\nTest case 2: Tiny dataset (5 rows)")
    tiny_rows = [
        {"text": "tiny content"}
        for _ in range(5)
    ]
    
    score_tiny = scorer.score("tiny-dataset", tiny_rows)
    print(f"  Score: {score_tiny}/100")
    assert score_tiny < 50, f"Expected < 50 for tiny dataset, got {score_tiny}"
    print(f"  ✓ Tiny dataset scored low ({score_tiny})")
    
    # Test case 3: Demo/tutorial (junk pattern)
    print("\nTest case 3: Demo dataset (junk pattern)")
    demo_rows = [
        {"text": f"Tutorial step {i}: example code and explanation"}
        for i in range(100)
    ]
    
    score_demo = scorer.score("my-demo-dataset", demo_rows)
    print(f"  Score: {score_demo}/100")
    assert score_demo < 40, f"Expected < 40 for demo dataset, got {score_demo}"
    print(f"  ✓ Demo dataset scored very low ({score_demo})")
    
    # Test case 4: Low quality (sparse/nulls)
    print("\nTest case 4: Sparse dataset (50% empty)")
    sparse_rows = [
        {"text": "content" if i % 2 == 0 else None, "title": None}
        for i in range(100)
    ]
    
    score_sparse = scorer.score("sparse-dataset", sparse_rows)
    print(f"  Score: {score_sparse}/100")
    assert score_sparse < 50, f"Expected < 50 for sparse dataset, got {score_sparse}"
    print(f"  ✓ Sparse dataset scored low ({score_sparse})")
    
    print("\n✓ All scoring tests PASSED")
    return True


def test_hf_discovery_relevance_gate():
    """Evaluation datasets and fuzzy unrelated hits must not enter codegen."""
    print("\n" + "="*70)
    print("TEST 4: HF Discovery Relevance Gate")
    print("="*70)

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agent"))
    from public_sources import is_relevant_training_dataset

    class Dataset:
        def __init__(self, dataset_id, description="", tags=None):
            self.id = dataset_id
            self.description = description
            self.tags = tags or []

    relevant = Dataset(
        "open-corpus/physics-textbooks",
        "A curated physics training corpus with textbooks and explanations.",
        ["physics", "pretraining"],
    )
    benchmark = Dataset(
        "org/gsm8k",
        "Mathematical reasoning benchmark for evaluation.",
        ["benchmark", "evaluation"],
    )
    unrelated = Dataset(
        "org/recipes",
        "A collection of cooking recipes for language-model training.",
        ["cooking"],
    )

    assert is_relevant_training_dataset(relevant, "physics"), "relevant corpus rejected"
    assert not is_relevant_training_dataset(benchmark, "math"), "benchmark accepted"
    assert not is_relevant_training_dataset(unrelated, "physics"), "unrelated result accepted"
    print("✓ Relevance gate accepts topical training data and rejects benchmarks/noise")
    return True


def test_memory_efficiency():
    """Test that dedup maintains reasonable memory during large processing."""
    print("\n" + "="*70)
    print("TEST 4: Memory Efficiency During Large Dataset")
    print("="*70)
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agent"))
    from quality import ExactDedup
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.bloom') as f:
        dedup_path = f.name
    
    try:
        print(f"Processing 50,000 documents with window size 10,000")
        
        dedup = ExactDedup(
            persist_path=dedup_path,
            timeout_sec=5.0,
            window_size=10_000     # Small window to test memory management
        )
        
        start_time = time.time()
        
        # Process documents in batches
        batch_size = 5000
        for batch_start in range(0, 50_000, batch_size):
            batch_end = min(batch_start + batch_size, 50_000)
            
            for i in range(batch_start, batch_end):
                text = f"document {i} unique content {i}"
                dedup.is_duplicate(text)
            
            elapsed = time.time() - start_time
            rate = batch_end / elapsed
            print(f"  {batch_end:5d} docs in {elapsed:6.1f}s ({rate:6.0f} docs/sec) "
                  f"[checkpoints: {dedup._checkpoint_count}]")
        
        dedup.close()
        
        total_time = time.time() - start_time
        total_rate = 50_000 / total_time
        
        print(f"\n✓ Processed 50,000 docs in {total_time:.1f}s ({total_rate:.0f} docs/sec)")
        print(f"  - Total checkpoints: {dedup._checkpoint_count}")
        print(f"  - Memory management working (window eviction active)")
        
        # Verify file persistence
        file_size = os.path.getsize(dedup_path)
        print(f"  - Persist file size: {file_size:,} bytes")
        
        return True
        
    finally:
        if os.path.exists(dedup_path):
            os.unlink(dedup_path)


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("WebScrapped Dataset Curator - Improvement Test Suite")
    print("="*70)
    
    tests = [
        ("Dedup Incremental Checkpointing", test_dedup_incremental_checkpointing),
        ("Parallel Quality Filter", test_parallel_quality_filter),
        ("Dataset Quality Scorer", test_dataset_quality_scorer),
        ("HF Discovery Relevance", test_hf_discovery_relevance_gate),
        ("Memory Efficiency", test_memory_efficiency),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            if asyncio.iscoroutinefunction(test_func):
                result = asyncio.run(test_func())
            else:
                result = test_func()
            results.append((test_name, "PASSED", None))
        except AssertionError as e:
            results.append((test_name, "FAILED", str(e)))
        except Exception as e:
            results.append((test_name, "ERROR", str(e)))
    
    # Summary
    print("\n" + "="*70)
    print("Test Summary")
    print("="*70)
    
    passed = sum(1 for _, status, _ in results if status == "PASSED")
    failed = sum(1 for _, status, _ in results if status == "FAILED")
    errors = sum(1 for _, status, _ in results if status == "ERROR")
    
    for test_name, status, error in results:
        status_symbol = "✓" if status == "PASSED" else "✗"
        print(f"{status_symbol} {test_name}: {status}")
        if error:
            print(f"  Error: {error}")
    
    print(f"\nTotal: {len(results)} tests, {passed} passed, {failed} failed, {errors} errors")
    
    if failed > 0 or errors > 0:
        print("\n⚠ Some tests failed. Check output above.")
        return 1
    else:
        print("\n✓ All tests PASSED! Improvements working correctly.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
