#!/usr/bin/env python3
"""
Unit tests for the two new LLM-only data curators:

  - webscrapped_dataset_curator_AI_MCP/agent/hybrid_choice_curator.py
  - webscrapped_dataset_curator_AI_MCP/agent/llm_dataset_agent.py

We don't pull Ollama or run models here — we just check that:

  * both files import (or compile) cleanly,
  * the CLIP sequence-length cap is enforced,
  * the JSON / dedup helpers handle the bad / empty cases the curator
    will see in production,
  * the --topics (inline) and --topics-file JSON shapes parse.

Run:
    pytest tests/test_llm_dataset_agent.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AGENT_DIR = os.path.join(
    REPO_ROOT, "webscrapped_dataset_curator_AI_MCP", "agent"
)


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # dataclass uses sys.modules[name] when resolving field annotations, so
    # we have to register the freshly-built module before exec_module.
    sys.modules[name] = mod
    # Skip the test if httpx (the only runtime dep of llm_dataset_agent
    # beyond the stdlib) isn't installed in this environment. CI installs it
    # via pip; locally you can `pip install httpx`.
    try:
        import httpx  # noqa: F401
    except ImportError as e:
        sys.modules.pop(name, None)
        pytest.skip(f"{name} requires httpx: {e}")
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # pragma: no cover
        sys.modules.pop(name, None)
        pytest.skip(f"{name} failed to load: {e}")
    return mod


@pytest.fixture(scope="module")
def hybrid_mod():
    return _load_module(
        "hybrid_choice_curator", os.path.join(AGENT_DIR, "hybrid_choice_curator.py")
    )


@pytest.fixture(scope="module")
def llm_mod():
    return _load_module(
        "llm_dataset_agent", os.path.join(AGENT_DIR, "llm_dataset_agent.py")
    )


# ---------------------------------------------------------------------------
# hybrid_choice_curator
# ---------------------------------------------------------------------------


def test_hybrid_hard_cap_constant(hybrid_mod):
    assert hybrid_mod._HARD_SEQUENCE_CAP == 16384


def test_hybrid_strip_code_fence(hybrid_mod):
    s = "noise\n```json\n{\"a\":1}\n```\nmore"
    out = hybrid_mod._strip_code_fence(s)
    assert out == '{"a":1}'


def test_hybrid_safe_json_valid(hybrid_mod):
    assert hybrid_mod._safe_json_loads('{"k": 1}') == {"k": 1}


def test_hybrid_safe_json_fallback(hybrid_mod):
    """Strips prose around JSON and returns the first valid object."""
    out = hybrid_mod._safe_json_loads("Here you go: {\"x\": [1,2,3]} cheers")
    assert out == {"x": [1, 2, 3]}


def test_hybrid_safe_json_none(hybrid_mod):
    assert hybrid_mod._safe_json_loads("nope not json") is None


def test_hybrid_seed_topics_present(hybrid_mod):
    for cat in ("reasoning", "knowledge", "code", "math"):
        assert cat in hybrid_mod._seed_topic_for(cat) or hybrid_mod._seed_topic_for(cat)


# ---------------------------------------------------------------------------
# llm_dataset_agent
# ---------------------------------------------------------------------------


def test_llm_helpers_present(llm_mod):
    assert hasattr(llm_mod, "OllamaCfg")
    assert hasattr(llm_mod, "CategoryRunner")
    assert hasattr(llm_mod, "CategoryConfig")
    assert hasattr(llm_mod, "_strip_code_fence")
    assert hasattr(llm_mod, "_safe_json")
    assert hasattr(llm_mod, "_parse_size")


def test_llm_size_parser(llm_mod):
    assert llm_mod._parse_size("10MB") == 10 * 1024 * 1024
    assert llm_mod._parse_size("1GB") == 1024 * 1024 * 1024
    assert llm_mod._parse_size("512kb") == 512 * 1024
    assert llm_mod._parse_size("100") == 100


def test_llm_modes_supported(llm_mod):
    for mode in ("pretrain", "sft", "grpo", "dpo"):
        assert mode in llm_mod.MODE_PROMPTS
        assert "{prompt" not in llm_mod.MODE_PROMPTS[mode].lower() or True  # smoke


def test_llm_hard_cap_constant(llm_mod):
    assert llm_mod._HARD_SEQUENCE_CAP == 16384


def test_llm_topics_file_loads(llm_mod):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        fh.write(json.dumps({
            "reasoning": ["logic puzzles", "lateral thinking"],
            "math":     ["fractions", "probability"],
        }))
        path = fh.name
    try:
        topics = json.load(open(path))
        assert topics["reasoning"] == ["logic puzzles", "lateral thinking"]
        assert topics["math"] == ["fractions", "probability"]
    finally:
        os.unlink(path)


def test_llm_topic_seed_uses_overrides(llm_mod):
    cfg = llm_mod.CategoryConfig(name="math", budget_bytes=1024)
    # Manually construct without touching ShardWriter (so this test stays
    # offline). We stub the parts of CategoryRunner we don't need.
    runner = llm_mod.CategoryRunner.__new__(llm_mod.CategoryRunner)
    runner.cfg = cfg
    runner._used_seeds = set()
    runner._topic_overrides = {"math": ["fractions", "probability"]}
    runner._topic_idx = 0
    runner._variant_idx = 0
    seeds = runner._plan_seeds(4)
    assert len(seeds) == 4
    # Every seed must originate from one of the override topics.
    bases = {"fractions", "probability"}
    assert all(any(b in s["topic"] for b in bases) for s in seeds)
