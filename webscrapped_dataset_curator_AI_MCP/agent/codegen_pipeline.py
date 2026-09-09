#!/usr/bin/env python3
"""
codegen_pipeline.py

A deliberately simpler alternative to dataset_agent.py's per-row async
pipeline (search -> extract -> LLM-judge -> dedup -> write, one row at a
time, for every single document). That approach is thorough but slow and
complex: an Ollama call per document, an async governor, a dedup layer
that has to stay bounded across the whole run, etc.

This module does the same job the way build_dataset.py / download_sft_data.py
/ download_grpo_data.py already do it by hand: write ONE plain Python
extractor script per dataset (a `load_dataset(..., streaming=True)` loop +
a small function mapping that dataset's specific columns to the target
schema), then just run it. The only difference from those reference
scripts is *who* writes the extractor function -- instead of a human
hand-coding one entry per dataset in a SOURCES dict, an LLM call writes it
once per dataset, after being shown that dataset's actual columns and a
few real rows. After that one generation step, everything is plain,
synchronous, fast Python with zero further LLM calls -- exactly like the
reference scripts.

Two phases, used the same way for both public datasets and live web
crawling:

    PUBLIC DATASETS (--public-only)
        1. discover  -- reuse public_sources.discover_hf_datasets() to find
           candidate datasets for a category (same as dataset_agent.py).
        2. sample    -- stream the first N rows, note the columns.
        3. codegen   -- ask Ollama to write a standalone script (import
           quality.py's ExactDedup/ShardWriter/quality filters, same as
           build_dataset.py) that streams the FULL dataset, maps this
           dataset's specific columns to the target schema, filters,
           dedups, and writes shards.
        4. validate  -- py_compile it; on failure, send the error back to
           Ollama once or twice to fix, rather than giving up.
        5. run       -- plain `subprocess.run`, output streamed to both the
           console and a per-dataset log file.

    LIVE WEB CRAWL (default, no --public-only)
        1. crawl-raw -- gather a batch of raw {url, text} pages via the
           MCP scraper (search + extract, no LLM judge, no per-row work)
           into one JSONL file, up to a byte budget with headroom for
           later filtering losses.
        2. codegen   -- show Ollama a few raw samples and ask for a script
           that reads the raw batch, cleans/filters/dedups it (via the
           same quality.py functions), and writes final shards.
        3. validate + run, same as above.

Usage:
    python codegen_pipeline.py --target-size 500MB --public-only \
        --categories web,knowledge,math --out-dir ./data --mode pretrain

    python codegen_pipeline.py --target-size 200MB \
        --categories web,knowledge --out-dir ./data --mode pretrain

    # Tune how aggressively --public-only discovers candidate datasets:
    python codegen_pipeline.py --target-size 5GB --public-only \
        --categories web,math --discover-limit 20 \
        --max-candidates-to-try 8 --max-total-considered 100
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import itertools
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import time
from typing import Optional

import httpx

sys.path.insert(0, os.path.dirname(__file__))
from public_sources import discover_hf_datasets, discover_hf_configs, schema_is_suitable
from topics import HUB_SEARCH_KEYWORDS, TOPIC_SEEDS

# Optional LangGraph reasoning codegen
try:
    from codegen_graph import generate_script_with_reasoning as _reasoning_codegen
    _HAS_REASONING = True
except ImportError:
    _HAS_REASONING = False

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
QUALITY_PY_PATH = os.path.join(os.path.dirname(__file__), "quality.py")

# ---------------------------------------------------------------------------
# Generated scripts are told (see _QUALITY_API_SUMMARY below) to import
# quality.py by adding their OWN directory to sys.path -- which only works
# if quality.py actually lives next to them. That's true when --out-dir is
# somewhere under this codebase, but as soon as --out-dir points anywhere
# else (a different drive, /mnt/data, a mounted volume, etc.) the generated
# script's directory (<out-dir>/_generated_scripts) has nothing in it but
# the script itself, and every run fails with "ModuleNotFoundError: No
# module named 'quality'" before it ever gets to the real work. Fix: stage
# a fresh copy of quality.py into <out-dir>/_generated_scripts up front, so
# "same directory" is actually true regardless of where --out-dir points.
# ---------------------------------------------------------------------------

def _stage_shared_modules(scripts_dir: str) -> None:
    """Copies quality.py (the only local module generated scripts import)
    into scripts_dir so it's available no matter where --out-dir is. Safe
    to call every run -- always re-copies so an edited quality.py doesn't
    leave stale copies behind in old output directories."""
    os.makedirs(scripts_dir, exist_ok=True)
    dest = os.path.join(scripts_dir, "quality.py")
    shutil.copy2(QUALITY_PY_PATH, dest)
    log_dim(f"  staged quality.py -> {dest} (so generated scripts can "
            f"`import quality` regardless of where --out-dir points)")

# ---------------------------------------------------------------------------
# Interpreter / environment -- every subprocess this module launches (the
# generated extractor scripts, py_compile, the MCP server) is spawned with
# sys.executable, i.e. THIS process's own interpreter, so they all share
# whatever venv/conda env is currently active and see the same installed
# requirements. env=os.environ.copy() is passed explicitly too, so PATH,
# VIRTUAL_ENV, HF_TOKEN, OLLAMA_URL, etc. all carry through rather than
# relying on subprocess's default inherit-parent-env behavior.
# ---------------------------------------------------------------------------

SUBPROCESS_ENV = os.environ.copy()


def _env_banner() -> None:
    """Prints which interpreter/env is about to be used, and does a quick,
    non-fatal check for the packages the pipeline (and the scripts it will
    generate) rely on, so a missing-dependency problem shows up immediately
    instead of surfacing later as a cryptic runtime failure in a generated
    script's own [FATAL ERROR CAUGHT] line."""
    venv = os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_DEFAULT_ENV")
    log_header("Environment")
    log_info(f"interpreter : {sys.executable}")
    log_info(f"python      : {sys.version.split()[0]}")
    log_info(f"active env  : {venv or '(none detected -- system/base interpreter)'}")
    for pkg in ("datasets", "httpx", "mcp"):
        found = importlib.util.find_spec(pkg) is not None
        (log_success if found else log_warn)(
            f"{pkg:<10} {'available' if found else 'NOT FOUND -- pip install ' + pkg} "
            f"(in {os.path.basename(sys.executable)}'s env)"
        )


# ---------------------------------------------------------------------------
# Colorized console logging -- plain ANSI, no external dependency. Auto-
# disabled when stdout isn't a real terminal or NO_COLOR is set, so piping
# to a file or CI log never ends up full of escape codes. Subprocess output
# streamed from generated scripts is colorized for the console the same way
# but always written PLAIN to the per-dataset log file (see
# run_generated_script) so log files stay grep-friendly.
# ---------------------------------------------------------------------------

class _Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    GRAY = "\033[90m"
    B_RED = "\033[91m"
    B_GREEN = "\033[92m"
    B_YELLOW = "\033[93m"
    B_BLUE = "\033[94m"
    B_MAGENTA = "\033[95m"
    B_CYAN = "\033[96m"


_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


def _paint(text: str, *codes: str) -> str:
    if not _COLOR or not text:
        return text
    return "".join(codes) + text + _Ansi.RESET


def log_header(text: str) -> None:
    bar = "─" * max(20, min(78, len(text) + 4))
    print(_paint(f"\n{bar}", _Ansi.B_CYAN, _Ansi.BOLD))
    print(_paint(f"  {text}", _Ansi.B_CYAN, _Ansi.BOLD))
    print(_paint(bar, _Ansi.B_CYAN, _Ansi.BOLD))


def log_section(category: str, text: str) -> None:
    print(_paint(f"[{category}] ", _Ansi.B_MAGENTA, _Ansi.BOLD) + text)


def log_info(text: str) -> None:
    print(_paint("  ℹ ", _Ansi.B_BLUE) + text)


def log_step(text: str) -> None:
    print(_paint("  ▸ ", _Ansi.B_CYAN) + text)


def log_success(text: str) -> None:
    print(_paint("  ✔ ", _Ansi.B_GREEN, _Ansi.BOLD) + _paint(text, _Ansi.GREEN))


def log_warn(text: str) -> None:
    print(_paint("  ⚠ ", _Ansi.B_YELLOW, _Ansi.BOLD) + _paint(text, _Ansi.YELLOW))


def log_error(text: str) -> None:
    print(_paint("  ✘ ", _Ansi.B_RED, _Ansi.BOLD) + _paint(text, _Ansi.RED))


def log_dim(text: str) -> None:
    print(_paint(text, _Ansi.GRAY))


def _colorize_passthrough(line: str) -> str:
    """Colorizes one line of a generated script's stdout for console
    display only -- the caller writes the original, uncolored `line` to
    the log file separately."""
    if not _COLOR:
        return line
    stripped = line.rstrip("\n")
    if stripped.startswith("[FATAL ERROR CAUGHT]"):
        return _paint(stripped, _Ansi.B_RED, _Ansi.BOLD) + "\n"
    if stripped.startswith("RESULT_JSON:"):
        return _paint(stripped, _Ansi.B_GREEN, _Ansi.BOLD) + "\n"
    low = stripped.lower()
    if "warn" in low[:20]:
        return _paint(stripped, _Ansi.B_YELLOW) + "\n"
    if "error" in low[:20] or "traceback" in low[:20]:
        return _paint(stripped, _Ansi.RED) + "\n"
    return _paint(stripped, _Ansi.GRAY) + "\n"


# ---------------------------------------------------------------------------
# Target schemas -- same three the hand-written reference scripts use.
# ---------------------------------------------------------------------------

MODE_SCHEMAS = {
    "pretrain": {
        "record_shape": '{"text": str, "source": str, "category": str}',
        "explanation": (
            "text is the full document body (article text, a Q&A pair joined "
            "into one block, whatever prose the dataset provides). No prompt/"
            "answer split needed."
        ),
    },
    "sft": {
        "record_shape": '{"prompt": str, "thinking": str, "answer": str, "source": str, "category": str}',
        "explanation": (
            "prompt is the question/instruction, answer is the final answer/"
            "solution, thinking is the chain-of-thought/derivation if the "
            "dataset has one (else an empty string \"\" -- never fabricate one). "
            "If the dataset has a single combined solution field with both "
            "reasoning and a final answer, put the reasoning portion in "
            "thinking and just the final answer/result in answer."
        ),
    },
    "grpo": {
        "record_shape": '{"prompt": str, "answer": str, "source": str, "category": str}',
        "explanation": (
            "prompt is the question, answer is ONLY the canonical ground-truth "
            "answer (numeric, boxed, or a short comparable string) -- no "
            "reasoning trace at all, since GRPO generates its own rollout."
        ),
    },
}


# ---------------------------------------------------------------------------
# Ollama call -- plain synchronous HTTP, no batching/async machinery needed
# since this is one call per *dataset*, not per row.
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, timeout: float = 240.0, log_path: Optional[str] = None,
                 label: str = "") -> str:
    """Streams the generation from Ollama (stream=True) instead of waiting
    for the whole response, so the prompt and the model's output can both
    be shown live -- lets you watch/validate what's actually being sent
    and generated instead of staring at a blank screen for up to
    `timeout` seconds.

    The full prompt is printed to the console (boxed, dimmed) before the
    call, and every token Ollama streams back is echoed live as it
    arrives. If `log_path` is given, the full prompt AND the full
    streamed response are also appended to `<log_path>.ollama.log`
    (plain text, no ANSI codes) so you can review a run afterward even if
    you weren't watching the console at the time."""
    header = f"Ollama call{f' -- {label}' if label else ''} (model={OLLAMA_MODEL})"
    log_header(header)

    log_fh = None
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        log_fh = open(f"{log_path}.ollama.log", "a", encoding="utf-8")
        log_fh.write(f"\n{'=' * 80}\n"
                      f"# {label or 'ollama call'} @ {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                      f"{'=' * 80}\n## PROMPT\n{prompt}\n\n## RESPONSE (streamed)\n")
        log_dim(f"  full transcript -> {log_path}.ollama.log")

    print(_paint("  ┌─ PROMPT " + "─" * 60, _Ansi.B_BLUE, _Ansi.BOLD))
    for pline in prompt.splitlines() or [""]:
        print(_paint("  │ ", _Ansi.B_BLUE) + _paint(pline, _Ansi.DIM))
    print(_paint("  └" + "─" * 70, _Ansi.B_BLUE, _Ansi.BOLD))

    print(_paint("  ┌─ OLLAMA OUTPUT (live) " + "─" * 46, _Ansi.B_GREEN, _Ansi.BOLD))
    sys.stdout.write(_paint("  │ ", _Ansi.B_GREEN))
    sys.stdout.flush()

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        # Reasoning-capable models (qwen3, deepseek-r1, ornith, ...) emit a
        # <think>...</think> block by default. This call expects the
        # response to be nothing but a python code block; if thinking prose
        # leaks in (or a partial/mismatched fence swallows some of it),
        # _extract_code_block() can end up returning a mix of reasoning
        # text and real code, which is exactly what produces syntax errors
        # like "return outside function" -- the "return" was actually
        # inside a function in the model's real code, but got separated
        # from its enclosing def by leaked reasoning lines. Disable
        # thinking explicitly so `response` is only ever the code.
        # Harmless no-op on models without extended thinking.
        "think": False,
    }
    chunks = []
    try:
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{OLLAMA_URL}/api/generate", json=payload) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        obj = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    piece = obj.get("response", "")
                    if piece:
                        chunks.append(piece)
                        # keep the left margin lined up across the wrapped/streamed text
                        sys.stdout.write(_paint(piece.replace("\n", "\n  │ "), _Ansi.GREEN))
                        sys.stdout.flush()
                        if log_fh:
                            log_fh.write(piece)
                            log_fh.flush()
                    if obj.get("done"):
                        break
    finally:
        print()
        print(_paint("  └" + "─" * 70, _Ansi.B_GREEN, _Ansi.BOLD))
        if log_fh:
            log_fh.close()

    return "".join(chunks)


def _extract_code_block(text: str) -> str:
    """Ollama almost always wraps code in ```python fences even when told
    not to. Pull the largest fenced block out if present, else assume the
    whole response is code.

    Belt-and-suspenders against reasoning-model leakage: `think: false` in
    call_ollama's payload is supposed to suppress <think> blocks, but on
    some Ollama versions/models it doesn't fully suppress it. Strip any
    <think>...</think> span (including an unterminated trailing one)
    before fence-matching, so a leaked reasoning line never ends up
    spliced into the returned code."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    return text.strip() + "\n"


# ---------------------------------------------------------------------------
# PHASE 1a (public datasets): discover + sample
# ---------------------------------------------------------------------------

_UNSUPPORTED_FEATURE_TYPES = {
    "Image", "Audio", "Video", "Array2D", "Array3D", "Array4D", "Array5D",
}


def _unsupported_feature_column(features) -> Optional[str]:
    """Inspects a `datasets.Features` mapping (available on a streaming
    dataset without pulling any rows) and returns the name of the first
    column whose type is unsupported for this text-only pipeline, or None
    if every column looks safe. Also looks one level into Sequence(...)
    wrappers, e.g. Sequence(Image())."""
    if not features:
        return None
    for col_name, feat in features.items():
        feat_type = type(feat).__name__
        if feat_type in _UNSUPPORTED_FEATURE_TYPES:
            return col_name
        inner = getattr(feat, "feature", None)
        if inner is not None and type(inner).__name__ in _UNSUPPORTED_FEATURE_TYPES:
            return col_name
    return None


def _row_has_unsupported_value(value) -> bool:
    """Belt-and-suspenders fallback for the (rarer) case where a dataset's
    declared Features don't reveal a binary column -- e.g. custom loading
    scripts -- but an actual sampled row still contains a non-JSON-safe
    object such as a PIL image, raw bytes, or a numpy array. Recurses into
    dicts/lists since HF rows are often nested."""
    if isinstance(value, dict):
        return any(_row_has_unsupported_value(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_row_has_unsupported_value(v) for v in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return False
    # Anything else -- PIL.Image.Image, bytes/bytearray, numpy arrays,
    # torch tensors, etc. -- is not something this text pipeline supports.
    return True


def sample_hf_dataset(dataset_id: str, config: Optional[str], split: str = "train",
                       n: int = 12) -> Optional[dict]:
    """Streams the first n rows of one dataset/config/split and returns
    {"columns": [...], "rows": [...]}, or None if it can't be opened at all
    (gated, doesn't exist, no matching split -- all treated as skip-this-
    candidate rather than fatal, same convention as public_sources.py) OR
    if it carries an unsupported dtype (images/audio/video/tensors) that
    this text-only pipeline can never turn into JSONL -- such datasets are
    skipped here, before any full download is ever kicked off."""
    try:
        from datasets import load_dataset
    except ImportError:
        log_error("`datasets` package not installed -- pip install datasets")
        return None
    for try_split in (split, "train", "validation", "test"):
        try:
            ds = load_dataset(dataset_id, config, split=try_split, streaming=True)

            bad_col = _unsupported_feature_column(getattr(ds, "features", None))
            if bad_col:
                log_warn(f"skipping {dataset_id} (config={config}): column "
                         f"'{bad_col}' has an unsupported dtype (image/audio/"
                         f"video/tensor) for this text-only pipeline")
                return None

            rows = list(itertools.islice(ds, n))
            if not rows:
                continue

            for row in rows:
                if any(_row_has_unsupported_value(v) for v in row.values()):
                    log_warn(f"skipping {dataset_id} (config={config}): sampled "
                             f"rows contain an unsupported (non-JSON-serializable) "
                             f"value for this text-only pipeline")
                    return None

            columns = sorted(rows[0].keys())

            if not schema_is_suitable(columns):
                # Same gate dataset_agent.py's public_sources path uses --
                # applied HERE, before codegen, is the expensive half of
                # the fix: without this, a dataset with no usable text/
                # prompt/answer/conversation column still gets a full
                # Ollama codegen call (which will hallucinate SOME mapping
                # rather than refuse -- it was never told "no" is an
                # option) followed by a full-dataset streaming download,
                # and only shows up as wasted time/junk output much later.
                # Rejecting on the columns alone, from the cheap n-row
                # sample already in hand, means bad datasets cost one
                # `sample_hf_dataset` call and nothing more.
                log_warn(f"skipping {dataset_id} (config={config}): columns {columns} "
                         f"don't match any known prompt/answer/text/conversation "
                         f"pattern -- rejecting before codegen, not worth an LLM call "
                         f"or a full download")
                return None

            return {"columns": columns, "rows": rows, "split": try_split}
        except Exception:
            continue
    return None


def discover_candidates(category: str, limit: int = 5,
                        language: Optional[str] = None) -> list:
    """Same discovery keywords dataset_agent.py's --public-only path uses
    (topics.HUB_SEARCH_KEYWORDS), so results are consistent between the two
    pipelines. When *language* is given (comma-separated codes), appends
    each language code to every keyword to find datasets in those languages
    at discovery time (not as a post-hoc content filter)."""
    candidates = []
    seen = set()
    keywords = HUB_SEARCH_KEYWORDS.get(category, [category])
    languages = [l.strip() for l in language.split(",")] if language else [None]
    for kw in keywords:
        for lang in languages:
            query = f"{kw} {lang}".strip() if lang else kw
            for dataset_id in discover_hf_datasets(query, limit=limit):
                if dataset_id not in seen:
                    seen.add(dataset_id)
                    candidates.append(dataset_id)
    return candidates


# ---------------------------------------------------------------------------
# PHASE 1b (live web crawl): gather a raw batch, no LLM calls yet
# ---------------------------------------------------------------------------

async def _crawl_raw_batch_async(category: str, byte_budget: int, raw_path: str,
                                  max_results_per_query: int = 8) -> int:
    """Runs the MCP scraper's search()+extract() over this category's seed
    queries (topics.TOPIC_SEEDS) and appends {"url","text"} lines to
    raw_path until byte_budget is reached. No filtering/dedup/LLM calls
    here at all -- purely "get raw material fast", same spirit as a normal
    web crawler. Filtering happens once, afterward, in the generated
    cleanup script (phase 2)."""
    # Reused from dataset_agent.py rather than duplicated: MCP session
    # bootstrap + ScraperClient are already implemented there.
    from dataset_agent import ScraperClient, _find_server_path
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server_path = os.environ.get("MCP_SERVER_PATH") or _find_server_path()
    # command=sys.executable alone guarantees the right interpreter binary,
    # but the MCP stdio transport doesn't necessarily forward the parent's
    # full environment by default -- pass it explicitly so HF_TOKEN,
    # KAGGLE_*, OLLAMA_URL etc. from the active env reach the server too.
    server_params = StdioServerParameters(command=sys.executable, args=[server_path], env=SUBPROCESS_ENV)
    written_bytes = 0
    seen_urls = set()
    queries = TOPIC_SEEDS.get(category, [category])
    consecutive_empty_queries = 0

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout=30)
            scraper = ScraperClient(session)
            with open(raw_path, "a", encoding="utf-8") as raw_fh:
                for query in itertools.cycle(queries):
                    if written_bytes >= byte_budget:
                        break
                    bytes_before_query = written_bytes
                    try:
                        hits = await scraper.search(query, max_results=max_results_per_query)
                    except Exception as e:
                        log_warn(f"search failed for {query!r}: {e}")
                        consecutive_empty_queries += 1
                        if consecutive_empty_queries >= len(queries):
                            log_warn(f"[{category}] every seed query made no progress; stopping crawl")
                            break
                        continue
                    for hit in hits:
                        if written_bytes >= byte_budget:
                            break
                        url = hit.get("url") if isinstance(hit, dict) else None
                        if not url or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        try:
                            doc = await scraper.extract(url)
                        except Exception as e:
                            log_warn(f"extract failed for {url}: {e}")
                            continue
                        text = (doc or {}).get("text") or (doc or {}).get("content") or ""
                        if not text or len(text) < 50:
                            continue
                        line = json.dumps({"url": url, "text": text}, ensure_ascii=False) + "\n"
                        raw_fh.write(line)
                        written_bytes += len(line.encode("utf-8"))
                        if written_bytes % (1024 * 256) < len(line):
                            msg = _paint(
                                f"[{category}] raw crawl: {written_bytes/1024**2:.1f} MB "
                                f"/ {byte_budget/1024**2:.1f} MB", _Ansi.B_CYAN)
                            print(msg, end="\r")
                    if written_bytes == bytes_before_query:
                        consecutive_empty_queries += 1
                    else:
                        consecutive_empty_queries = 0
                    # itertools.cycle would otherwise keep retrying exhausted,
                    # blocked, or irrelevant seed queries indefinitely.
                    if consecutive_empty_queries >= len(queries):
                        log_warn(f"[{category}] every seed query made no progress; stopping crawl")
                        break
    print()
    return written_bytes


def crawl_raw_batch(category: str, byte_budget: int, raw_path: str) -> int:
    """Sync wrapper -- the rest of this module (and its CLI) stays plain
    synchronous code, matching build_dataset.py's style; only this one
    function dips into asyncio, because the MCP scraper protocol requires
    it, and that's hidden here."""
    os.makedirs(os.path.dirname(raw_path) or ".", exist_ok=True)
    log_section(category, f"crawling raw batch -> {raw_path} "
                f"(target {byte_budget/1024**2:.1f} MB)")
    return asyncio.run(_crawl_raw_batch_async(category, byte_budget, raw_path))


def sample_raw_batch(raw_path: str, n: int = 8) -> list:
    rows = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in itertools.islice(f, n):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# ---------------------------------------------------------------------------
# PHASE 2: codegen -- ask Ollama to write the extractor/cleanup script
# ---------------------------------------------------------------------------

_QUALITY_API_SUMMARY = """\
A module `quality.py` is importable from the same directory (add
`sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))` before
importing it) with these ALREADY-IMPLEMENTED functions/classes -- use them,
do not reimplement filtering or dedup logic yourself:

    passes_prose_quality_filter(text: str, min_doc_chars: int = 500) -> (bool, reason)
        Use for pretrain-mode "text" fields (or any free-form prose).

    passes_sft_pair_quality_filter(prompt: str, answer: str, min_chars: int = 20) -> (bool, reason)
        Use for sft-mode (prompt, answer) pairs.

    passes_grpo_pair_quality_filter(prompt: str, answer: str, min_chars: int = 20) -> (bool, reason)
        Use for grpo-mode (prompt, answer) pairs. Like the sft filter, PLUS
        it rejects answers the GRPO reward function cannot score (requires a
        \\boxed{...} expression, a number, or a short concrete token). This is
        critical for GRPO mode -- a freeform sentence answer will fail at
        reward time even though it passes the sft filter.

    passes_code_quality_filter(text: str, path: str, min_doc_chars: int = 500) -> (bool, reason)
        Use only if the category is "code".

    passes_extended_text_quality(text, min_chars=500, max_compression_ratio=0.35,
        max_line_repetition=0.15, max_adjacent_repetition=0.15, min_vocab_diversity=0.15,
        max_short_line_ratio=0.50, max_flagged_ngram_ratio=0.10, target_langs=None) -> (bool, reason)
        Stricter text quality gate for pretrain. Checks zlib compression ratio
        (boilerplate/logs are highly compressible), duplicate/adjacent-line repetition
        (templates/nav bars), vocabulary diversity (spam/keyword-stuffing),
        short-line ratio (navigation/cookie-banner lines), flagged n-gram ratio
        (copyright/ads/cookie-consent/nav patterns), and optional fasttext language
        detection. Returns (True, "ok") or (False, "reason:value"). Prefer this over
        passes_prose_quality_filter for higher-quality corpora.

    passes_extended_sft_quality(prompt: str, answer: str, min_chars=20,
        max_compression_ratio=0.35, max_flagged_ngram_ratio=0.15, target_langs=None) -> (bool, reason)
        Extended quality gate for SFT pairs. Same zlib compression, flagged
        n-gram, and language checks applied to the answer text. Prefer this over
        passes_sft_pair_quality_filter for higher-quality instruction data.
        NOT for grpo-mode -- use passes_grpo_pair_quality_filter instead.

    score_text_quality(text, min_chars=500, target_langs=None) -> float
        Continuous quality score in [0, 1] for weighted sampling. Considers
        compression ratio, vocabulary diversity, line/adjacent repetition, short
        lines, and flagged n-grams. Higher = better.

    detect_language(text, target_langs=None, threshold=0.5) -> (lang_or_None, scores)
        Optional fasttext-based language detection. Returns None if fasttext is
        not installed. Pass target_langs={"en"} to filter to English only.

    ExactDedup(persist_path: Optional[str] = None)
        .is_duplicate(text: str) -> bool   # call once per record on its
                                            # main text content before writing

    ShardWriter(out_dir: str, category: str)
        .write(record: dict)   # pass the full final record dict
        .close()
        .total_bytes / .total_docs   # read after the loop for a summary
"""

# ---------------------------------------------------------------------------
# Per-row error handling convention. Without this, models tend to wrap the
# per-row mapping logic in its own try/except that prints something like
# "Error processing row: {e}" and just `continue`s -- which is fine for a
# genuinely bad individual row (missing field, malformed value, etc.) but
# catastrophic when the bug is systemic (a NameError from an undefined
# variable, a wrong column name, ...): every single row fails the same way,
# the loop happily "succeeds" with 0 or near-0 docs written, prints a clean
# RESULT_JSON, and exits 0 -- so generate_validate_and_run sees no error at
# all and never triggers a repair. This block is included in both codegen
# prompts so every generated script fails LOUDLY on a systemic bug instead
# of silently degrading to zero output.
# ---------------------------------------------------------------------------
_ROW_ERROR_HANDLING_CONVENTION = """\
Per-row error handling convention (IMPORTANT):
- It's fine to skip an individual bad row (missing field, bad value, etc.)
  inside a per-row try/except -- but you MUST track consecutive identical
  failures. Keep a running count of consecutive rows that raised an
  exception with the same str(e) message. If that count reaches 5, this is
  a systemic bug (not a bad row) -- print a line starting with exactly
  "[FATAL ERROR CAUGHT]: " followed by the exception message, then stop the
  loop, close the writer, and print RESULT_JSON with whatever was written
  so far, then exit(1). Do NOT keep silently skipping rows forever on the
  same repeating error -- that produces a script which "succeeds" with
  little or no output and hides a real bug from the caller.
- Reset the consecutive-failure counter to 0 every time a row succeeds.
"""

# Runtime auto-fix rounds for the reasoning (--reasoning-model) path. The
# direct path gets its repair loop from generate_validate_and_run(); the
# reasoning path gets the same number of total generate+run attempts here.
_REASONING_MAX_ATTEMPTS = 5



def build_hf_codegen_prompt(category: str, mode: str, dataset_id: str, config: Optional[str],
                             split: str, columns: list, rows: list,
                             prior_error: Optional[str] = None) -> str:
    schema = MODE_SCHEMAS[mode]
    # rows should already be pure JSON-safe types -- sample_hf_dataset()
    # filters out anything with an unsupported dtype (images/audio/etc.)
    # before it ever gets here. default=str is only a last-ditch safety net
    # so a stray non-serializable value degrades to a string instead of
    # crashing the whole pipeline.
    sample_json = json.dumps(rows[:5], ensure_ascii=False, indent=2, default=str)[:4000]
    repair_note = ""
    if prior_error:
        repair_note = (
            f"\nThe previous version of this script failed with this error -- fix it, "
            f"keep everything else the same:\n{prior_error}\n"
        )
    return f"""You write ONE standalone Python script, nothing else. No explanation, no
markdown outside a single ```python code fence.

TASK: write a complete, runnable Python script that streams the Hugging Face
dataset "{dataset_id}" (Hub subset/config name: {config!r}, split="{split}")
in FULL (not just the sample below) via `datasets.load_dataset(...,
streaming=True)`, maps each row to this target record shape, filters,
dedups, and writes JSONL shards.

CRITICAL -- exact load_dataset call to use, do not deviate from this
parameter name: the Hub subset/config name goes in the `name` parameter,
NOT a parameter called `config`. `load_dataset()` has no `config=` keyword
at all; passing one raises "BuilderConfig ... doesn't have a 'config' key."
{("Use exactly: load_dataset(" + repr(dataset_id) + ", name=" + repr(config) + ", split=" + repr(split) + ", streaming=True)") if config else ("This dataset has no subset/config (config=None) -- do NOT pass a name= argument at all. Use exactly: load_dataset(" + repr(dataset_id) + ", split=" + repr(split) + ", streaming=True)")}

Target record shape for mode="{mode}":
    {schema['record_shape']}
    {schema['explanation']}
    Always set "source" to "{dataset_id}" and "category" to the value of a
    --category CLI arg (default "{category}").

This dataset's actual columns: {columns}
First few real rows (use these to figure out which column(s) map to which
target field -- do NOT guess generic column names like "text" if they aren't
in the list above):
{sample_json}

{_QUALITY_API_SUMMARY}
Script requirements:
- `import argparse` with `--target-size` (e.g. "500MB", parse with a helper
  you write: supports GB/MB/KB/B suffixes, case-insensitive) and `--out-dir`
  (default "./data") and `--category` (default "{category}") and
  `--min-doc-chars` (default 500).
- Loop over the streamed dataset, map columns -> target schema fields using
  this dataset's REAL column names from above.
- Skip rows that fail the appropriate quality.py filter or are exact
  duplicates (ExactDedup.is_duplicate on the main text/answer content).
- Write passing rows via ShardWriter(out_dir, category).write(record).
- Print progress roughly every 5 seconds: bytes written / target, docs
  written, filtered counts -- use plain print(), this runs as a subprocess
  whose stdout is captured to a log file.
- Stop once ShardWriter.total_bytes >= target_bytes, or the stream is
  exhausted (print a clear message either way).
- At the very end print one line starting with exactly "RESULT_JSON:"
  followed by a single-line JSON object: {{"actual_bytes": int, "docs": int}}
  -- the caller parses this line to build a manifest, so it must be the
  last line printed and must be valid JSON on that one line.
- Wrap the whole streaming loop in a broad try/except that prints the error
  and still calls ShardWriter.close() and prints the RESULT_JSON line with
  whatever was written so far, rather than crashing with a traceback and no
  usable output.

{_ROW_ERROR_HANDLING_CONVENTION}
{repair_note}
Output ONLY the script in a single ```python fence.
"""


def build_web_codegen_prompt(category: str, mode: str, raw_path: str, sample_rows: list,
                              prior_error: Optional[str] = None) -> str:
    schema = MODE_SCHEMAS[mode]
    sample_preview = json.dumps(
        [{"url": r.get("url"), "text": (r.get("text") or "")[:800]} for r in sample_rows[:4]],
        ensure_ascii=False, indent=2,
    )[:4000]
    repair_note = ""
    if prior_error:
        repair_note = (
            f"\nThe previous version of this script failed with this error -- fix it, "
            f"keep everything else the same:\n{prior_error}\n"
        )
    return f"""You write ONE standalone Python script, nothing else. No explanation, no
markdown outside a single ```python code fence.

TASK: write a complete, runnable Python script that reads a raw JSONL file of
scraped web pages (one {{"url": str, "text": str}} object per line -- the raw
markdown/text extracted from each page, likely still containing some nav/
boilerplate) and produces cleaned, filtered, deduped JSONL shards in this
target record shape for mode="{mode}":
    {schema['record_shape']}
    {schema['explanation']}
    Set "source" to the row's "url" and "category" to "{category}".

A few real sample rows from the raw file (look for recurring boilerplate
patterns across them -- nav menus, cookie notices, "subscribe" prompts, etc
-- and strip anything you notice that quality.py's junk-marker check
wouldn't already catch):
{sample_preview}

{_QUALITY_API_SUMMARY}
Script requirements:
- `import argparse` with `--raw-path` (default "{raw_path}"), `--target-size`
  (parse GB/MB/KB/B suffixes), `--out-dir` (default "./data"), `--category`
  (default "{category}"), `--min-doc-chars` (default 500).
- Read the raw JSONL file line by line (it can be large -- do NOT load it
  all into memory at once, iterate the file object).
- {"For pretrain mode: use the page text mostly as-is after cleanup (strip obvious boilerplate lines), pass through passes_prose_quality_filter." if mode == "pretrain" else "This raw batch is unstructured scraped prose with no natural prompt/answer split -- do your best to only keep pages that look like a coherent Q&A, tutorial, or worked-example (skip everything else), splitting into prompt/answer where a clear question/answer structure is visible in the text, else skip the page."}
- Apply ExactDedup on the main text content before writing.
- Write passing rows via ShardWriter(out_dir, category).write(record).
- Print progress roughly every 5 seconds like a normal long-running script.
- Stop once ShardWriter.total_bytes >= target_bytes, or the raw file is
  exhausted.
- At the very end print one line starting with exactly "RESULT_JSON:"
  followed by a single-line JSON object: {{"actual_bytes": int, "docs": int}}
  as the LAST line printed.
- Wrap the main loop in a broad try/except that still closes the writer and
  prints RESULT_JSON with whatever was produced so far, rather than crashing
  with no usable output.

{_ROW_ERROR_HANDLING_CONVENTION}
{repair_note}
Output ONLY the script in a single ```python fence.
"""


# ---------------------------------------------------------------------------
# Validate + repair loop, then run
# ---------------------------------------------------------------------------

def _py_compile_check(script_path: str) -> Optional[str]:
    """Returns None if the script compiles cleanly, else the error text."""
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", script_path],
        capture_output=True, text=True, env=SUBPROCESS_ENV,
    )
    return None if result.returncode == 0 else (result.stderr or result.stdout)


def _validate_generated_script(script_path: str, require_hf_loader: bool = False) -> Optional[str]:
    """Reject compilable prose or scripts missing required pipeline behavior."""
    try:
        with open(script_path, "r", encoding="utf-8") as handle:
            source = handle.read()
    except OSError as exc:
        return str(exc)
    if require_hf_loader and "load_dataset(" not in source:
        return "generated script does not load a Hugging Face dataset"
    if require_hf_loader and "streaming=True" not in source:
        return "generated script does not use streaming=True"
    if "ShardWriter" not in source or "RESULT_JSON:" not in source:
        return "generated script is missing required shard writing or result reporting"
    return None


def generate_and_validate_script(prompt_fn, script_path: str, max_repair: int = 2,
                                  prior_error: Optional[str] = None,
                                  log_path: Optional[str] = None,
                                  attempt_label: str = "",
                                  require_hf_loader: bool = False) -> bool:
    """prompt_fn(prior_error) -> prompt string. Generates, compiles, and on
    failure re-prompts with the exact error up to max_repair times. Returns
    True if a compiling script now exists at script_path.

    `prior_error` can be seeded from outside (e.g. a previous *runtime*
    failure passed in by generate_validate_and_run below) so the very first
    generation attempt already includes it, not just compile errors found
    here. `log_path`/`attempt_label` are forwarded to call_ollama so the
    prompt sent and the response streamed back are logged/labeled per
    attempt (see call_ollama's docstring)."""
    for attempt in range(max_repair + 1):
        stage = "generating" if attempt == 0 else f"repairing (attempt {attempt})"
        log_step(f"codegen: {stage} {_paint(os.path.basename(script_path), _Ansi.BOLD)}...")
        call_label = f"{os.path.basename(script_path)} -- {attempt_label or stage}"
        response = call_ollama(prompt_fn(prior_error), log_path=log_path, label=call_label)
        code = _extract_code_block(response)
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)
        error = _py_compile_check(script_path) or _validate_generated_script(
            script_path, require_hf_loader=require_hf_loader)
        if error is None:
            log_success(f"codegen: {os.path.basename(script_path)} compiles OK "
                        f"({attempt + 1} attempt(s))")
            return True
        log_warn(f"codegen: compile error, will retry:")
        log_dim(error[:500])
        prior_error = error
    log_error(f"codegen: giving up on {os.path.basename(script_path)} after "
              f"{max_repair + 1} attempt(s) -- skipping this source")
    return False


# Generated scripts are instructed to wrap their whole run in a broad
# try/except and print the caught exception instead of dying with a bare
# traceback (see _QUALITY_API_SUMMARY / build_*_codegen_prompt). Match that
# convention here so a runtime failure can be pulled back out of the
# captured output and fed to Ollama as a repair prompt, the same way a
# compile error already is.
_FATAL_ERROR_RE = re.compile(r"^\[FATAL ERROR CAUGHT\]:\s*(.*)$")

# Backstop for scripts that don't follow the _ROW_ERROR_HANDLING_CONVENTION
# instruction (models don't always comply). Catches the general family of
# messages a generated per-row try/except tends to print -- "Error
# processing row: ...", "Error on row ...", "Failed to process row: ...",
# etc. -- regardless of exact wording, so a systemic bug (same message
# every time) can be detected and the run aborted even if the script never
# prints the [FATAL ERROR CAUGHT] marker at all.
_GENERIC_ROW_ERROR_RE = re.compile(
    r"error\s+(?:processing|on|handling|parsing)\s+row.*?:\s*(.*)$", re.IGNORECASE)
# How many consecutive identical row-error messages before we conclude
# it's a systemic bug (not isolated bad data) and kill the run early
# rather than let it burn through the whole dataset producing nothing.
_ROW_ERROR_REPEAT_THRESHOLD = 5


def run_generated_script(script_path: str, target_size: str, out_dir: str, category: str,
                          min_doc_chars: int, log_path: str, extra_args: Optional[list] = None,
                          timeout_sec: float = 1800.0, idle_timeout_sec: float = 300.0) -> dict:
    """Runs the generated script as a plain subprocess, streaming its output
    live to both the console and a log file (so a long run can be tailed),
    and parses the trailing RESULT_JSON line for a manifest entry. Also
    watches for the script's own "[FATAL ERROR CAUGHT]: ..." line (or a
    non-zero exit with no RESULT_JSON at all, i.e. it crashed before even
    reaching its own try/except) and returns that under "error" so callers
    can decide whether to trigger a repair-and-rerun."""
    cmd = [sys.executable, script_path,
           "--target-size", target_size, "--out-dir", out_dir,
           "--category", category, "--min-doc-chars", str(min_doc_chars)]
    if extra_args:
        cmd.extend(extra_args)
    log_step(f"run: {' '.join(cmd)}")
    log_dim(f"    (using {sys.executable}, same env this pipeline is running in)")
    log_dim(f"    logging to {log_path}")
    result_json = {"actual_bytes": 0, "docs": 0}
    fatal_error = None
    tail_lines = []  # last few lines, in case it crashes with no FATAL marker at all
    last_row_error_msg = None
    row_error_repeat_count = 0
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    # Belt-and-suspenders alongside _stage_shared_modules() having already
    # copied quality.py next to script_path: also put script_path's own
    # directory on PYTHONPATH, so `import quality` still resolves even if
    # the generated script's own sys.path.insert line is missing/wrong.
    run_env = dict(SUBPROCESS_ENV)
    script_dir = os.path.dirname(os.path.abspath(script_path))
    run_env["PYTHONPATH"] = os.pathsep.join(
        p for p in (script_dir, run_env.get("PYTHONPATH")) if p)
    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1, env=run_env,
                                 start_new_session=True)
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        started_at = last_output_at = time.monotonic()
        while proc.poll() is None:
            now = time.monotonic()
            if now - started_at >= timeout_sec or now - last_output_at >= idle_timeout_sec:
                kind = "overall runtime" if now - started_at >= timeout_sec else "output inactivity"
                fatal_error = f"{kind} timeout ({timeout_sec if kind == 'overall runtime' else idle_timeout_sec:.0f}s)"
                log_warn(f"run: {fatal_error}; terminating stalled script")
                proc.terminate()
                break
            events = selector.select(timeout=min(1.0, max(0.1, idle_timeout_sec - (now - last_output_at))))
            if not events:
                continue
            line = proc.stdout.readline()
            if not line:
                continue
            last_output_at = time.monotonic()
            sys.stdout.write(_colorize_passthrough(line))
            log_fh.write(line)  # log file always gets the plain, uncolored line
            tail_lines.append(line)
            tail_lines[:] = tail_lines[-40:]
            m = _FATAL_ERROR_RE.match(line.strip())
            if m:
                fatal_error = m.group(1).strip()
            # Backstop: script didn't follow the FATAL-marker convention,
            # but is printing its own per-row error line repeatedly with
            # the identical message -- that's a systemic bug (e.g. a
            # NameError from an undefined variable), not per-row bad data.
            # Kill it now rather than let it silently "succeed" with
            # near-zero output after churning through the whole dataset.
            gm = _GENERIC_ROW_ERROR_RE.search(line.strip())
            if gm and fatal_error is None:
                msg = gm.group(1).strip()
                if msg and msg == last_row_error_msg:
                    row_error_repeat_count += 1
                else:
                    last_row_error_msg = msg
                    row_error_repeat_count = 1
                if row_error_repeat_count >= _ROW_ERROR_REPEAT_THRESHOLD:
                    fatal_error = (
                        f"Same per-row error repeated {row_error_repeat_count}+ times "
                        f"in a row (systemic bug, not isolated bad data): {msg}"
                    )
                    log_warn(f"run: detected repeating per-row error, stopping early: {msg[:200]}")
                    proc.terminate()
                    break
            if line.startswith("RESULT_JSON:"):
                try:
                    result_json = json.loads(line[len("RESULT_JSON:"):].strip())
                except json.JSONDecodeError:
                    pass
        selector.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.returncode != 0:
        log_warn(f"run: script exited with code {proc.returncode} "
                 f"(see {log_path}) -- using whatever RESULT_JSON it printed, if any")
        if fatal_error is None:
            # Crashed hard enough it never even hit its own try/except
            # (e.g. an ImportError before the loop starts) -- fall back to
            # the raw tail of output so there's still something to repair with.
            fatal_error = "".join(tail_lines[-15:]).strip() or f"process exited with code {proc.returncode}"
    elif fatal_error is None and result_json.get("docs", 0) == 0 and result_json.get("actual_bytes", 0) == 0:
        # Exited cleanly but wrote nothing at all -- often the same class of
        # bug (e.g. it caught its own error and printed RESULT_JSON with
        # zeros) without matching our marker regex exactly. Surface the tail
        # of output so a human/Ollama can see why nothing was produced.
        fatal_error = "".join(tail_lines[-15:]).strip() or None
    result_json["error"] = fatal_error
    return result_json


def _try_known_autofix(script_path: str, error: str) -> bool:
    """Mechanical, zero-LLM-call fix for a small set of *exactly* recognized
    error signatures that are common, unambiguous, and mechanically
    correctable in the generated script's source -- no need to burn an
    Ollama repair attempt (and risk it repeating the same mistake) for a
    bug this well-understood. Returns True if a fix was applied (caller
    should re-run without consuming a repair attempt), False otherwise.

    Currently handles: `load_dataset(..., config=X, ...)` -- the Hub
    subset/config parameter is called `name`, not `config`; passing
    `config=` routes the value into the internal BuilderConfig object
    instead and raises "BuilderConfig ... doesn't have a 'config' key."
    This is the single most common mistake models make here (they
    pattern-match prompt text like "config=None" into a kwarg), so it's
    worth a direct fix rather than a round trip through the LLM."""
    if "doesn't have a 'config' key" not in error:
        return False
    with open(script_path, "r", encoding="utf-8") as f:
        src = f.read()
    # Only rewrite `config=` when it appears as a keyword arg inside a
    # load_dataset(...) call, not anywhere else in the file.
    patched = re.sub(
        r"(load_dataset\s*\([^)]*?)\bconfig\s*=",
        r"\1name=",
        src,
    )
    if patched == src:
        return False  # signature matched but nothing to rewrite -- don't claim success
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(patched)
    log_success(f"codegen: auto-patched known load_dataset(config=...) -> "
                f"name=... mistake in {os.path.basename(script_path)}, no LLM call needed")
    return True


def post_filter_shards(
    out_dir: str,
    category: str,
    mode: str,
    min_doc_chars: int = 500,
    quality_thresholds: Optional[dict] = None,
    target_langs: Optional[set] = None,
) -> dict:
    """Programmatic safety-net post-filter that re-reads output shards after a
    generated script finishes and applies extended quality filters. This
    catches rows the LLM-generated script may have missed (e.g. if it only used
    the basic `passes_prose_quality_filter` instead of the stricter extended
    filters). Reads each shard JSONL, applies the extended quality gate, writes
    surviving rows to a new shard set, then atomically replaces the originals.

    Args:
        out_dir: Root output directory (shards live in <out_dir>/<category>/).
        category: Dataset category name.
        mode: One of "pretrain", "sft", "grpo".
        min_doc_chars: Minimum character threshold for extended quality gate.
        quality_thresholds: Dict of threshold overrides passed to the
            extended quality functions, or None for defaults.
        target_langs: Optional set of target language codes for language
            detection filtering (requires fasttext).

    Returns:
        dict with keys: "input_docs", "kept_docs", "filtered_docs",
        "input_bytes", "kept_bytes".
    """
    # Lazy-import here because quality.py is staged next to the generated
    # scripts, not necessarily in this process's sys.path at import time.
    # Insert the module directory so the import resolves.
    _qlib_dir = os.path.dirname(QUALITY_PY_PATH)
    if _qlib_dir not in sys.path:
        sys.path.insert(0, _qlib_dir)
    from quality import passes_extended_text_quality as _ext_prose
    from quality import passes_extended_sft_quality as _ext_sft
    from quality import passes_grpo_pair_quality_filter as _grpo_filter

    shard_dir = os.path.join(out_dir, category)
    if not os.path.isdir(shard_dir):
        log_warn(f"[post-filter] no shard directory at {shard_dir} -- nothing to filter")
        return {"input_docs": 0, "kept_docs": 0, "filtered_docs": 0,
                "input_bytes": 0, "kept_bytes": 0}

    # Gather existing shard files
    shard_pattern = re.compile(rf"^{re.escape(category)}_(\d+)\.jsonl$")
    shard_files = sorted(
        f for f in os.listdir(shard_dir) if shard_pattern.match(f)
    )
    if not shard_files:
        log_warn(f"[post-filter] no shard files found in {shard_dir}")
        return {"input_docs": 0, "kept_docs": 0, "filtered_docs": 0,
                "input_bytes": 0, "kept_bytes": 0}

    # Prepare extended quality kwargs
    q_kwargs = dict(quality_thresholds or {})
    if target_langs is not None:
        q_kwargs["target_langs"] = target_langs

    # Temp directory for filtered output
    tmp_dir = os.path.join(shard_dir, ".post_filter_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    from quality import ShardWriter

    # Compute input bytes BEFORE deleting originals
    input_bytes = sum(
        os.path.getsize(os.path.join(shard_dir, sf)) for sf in shard_files
    )

    writer = ShardWriter(out_dir=out_dir, category=category)
    input_docs = 0
    kept_docs = 0

    for sf in shard_files:
        sf_path = os.path.join(shard_dir, sf)
        with open(sf_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                input_docs += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if mode == "pretrain":
                    text = record.get("text", "")
                    ok, _ = _ext_prose(text, min_chars=min_doc_chars, **q_kwargs)
                elif mode == "grpo":
                    # GRPO answers must be machine-extractable by the reward
                    # function (numeric/boxed/short token) or the RL signal is
                    # junk from step one -- enforce it here too, not just in
                    # the codegen prompt.
                    prompt = record.get("prompt", "")
                    answer = record.get("answer", "")
                    ok, _ = _grpo_filter(prompt, answer, min_chars=min_doc_chars)
                else:
                    prompt = record.get("prompt", "")
                    answer = record.get("answer", "")
                    ok, _ = _ext_sft(prompt, answer, min_chars=min_doc_chars, **q_kwargs)

                if ok:
                    writer.write(record)
                    kept_docs += 1

    writer.close()

    # Remove originals and tmp dir if everything succeeded
    for sf in shard_files:
        os.remove(os.path.join(shard_dir, sf))
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Recalculate kept bytes from the new shards
    new_shards = sorted(
        f for f in os.listdir(shard_dir) if shard_pattern.match(f)
    )
    kept_bytes = sum(
        os.path.getsize(os.path.join(shard_dir, f)) for f in new_shards
    )

    filtered_docs = input_docs - kept_docs
    if filtered_docs > 0:
        log_info(f"[post-filter] {category}: filtered {filtered_docs}/{input_docs} "
                 f"docs via extended quality gate "
                 f"({kept_bytes/1024**2:.1f} MB kept of {input_bytes/1024**2:.1f} MB)")
    return {
        "input_docs": input_docs,
        "kept_docs": kept_docs,
        "filtered_docs": filtered_docs,
        "input_bytes": input_bytes,
        "kept_bytes": kept_bytes,
    }


def generate_validate_and_run(prompt_fn, script_path: str, target_size: str, out_dir: str,
                               category: str, min_doc_chars: int, log_path: str,
                               extra_args: Optional[list] = None, max_repair: int = 2,
                               timeout_sec: float = 1800.0, idle_timeout_sec: float = 300.0,
                               require_hf_loader: bool = False) -> dict:
    """Ties generate -> compile-validate -> run into one repair loop. A
    failure at EITHER stage (compile error, or a runtime "[FATAL ERROR
    CAUGHT]"/crash/zero-output from the actual run) is fed back into
    prompt_fn as prior_error and the script is regenerated, up to
    max_repair times total across both stages combined. This is what
    closes the gap that let a runtime bug like a bad load_dataset() kwarg
    slip through silently before: previously only compile errors triggered
    a rewrite, so a script that compiled fine but blew up at runtime just
    printed its FATAL line and was left alone."""
    prior_error = None
    result = {"actual_bytes": 0, "docs": 0, "error": None}
    for attempt in range(max_repair + 1):
        ok = generate_and_validate_script(
            prompt_fn, script_path, max_repair=0, prior_error=prior_error,
            log_path=log_path, attempt_label=f"attempt {attempt + 1}/{max_repair + 1}",
            require_hf_loader=require_hf_loader)
        if not ok:
            # generate_and_validate_script with max_repair=0 only fails on a
            # compile error with no more compile-retries left; treat that
            # compile error as this attempt's failure and loop again here.
            error = _py_compile_check(script_path)
            prior_error = error or prior_error
            log_warn(f"codegen: attempt {attempt + 1}/{max_repair + 1} failed to compile, "
                     f"{'retrying' if attempt < max_repair else 'giving up'}...")
            continue

        result = run_generated_script(
            script_path, target_size, out_dir, category, min_doc_chars,
            log_path=log_path, extra_args=extra_args, timeout_sec=timeout_sec,
            idle_timeout_sec=idle_timeout_sec,
        )
        if result.get("error") is None:
            return result

        # Try a free, instant mechanical fix before spending an LLM repair
        # attempt on a mistake we can already recognize and correct directly.
        if _try_known_autofix(script_path, result["error"]):
            result = run_generated_script(
                script_path, target_size, out_dir, category, min_doc_chars,
                log_path=log_path, extra_args=extra_args, timeout_sec=timeout_sec,
                idle_timeout_sec=idle_timeout_sec,
            )
            if result.get("error") is None:
                return result

        log_warn(f"codegen: runtime error on attempt {attempt + 1}/{max_repair + 1}:")
        log_dim(result["error"][:500])
        if attempt < max_repair:
            log_step(f"codegen: regenerating {os.path.basename(script_path)} with this "
                     f"error fed back to Ollama...")
        prior_error = result["error"]

    log_error(f"codegen: giving up on {os.path.basename(script_path)} after "
              f"{max_repair + 1} generate+run attempt(s)")
    return result


# ---------------------------------------------------------------------------
# Top-level: one category, either mode
# ---------------------------------------------------------------------------

def run_category_public(category: str, budget_bytes: int, out_dir: str, mode: str,
                        min_doc_chars: int, discover_limit: int = 5,
                        max_candidates_to_try: int = 3,
                        max_total_considered: int = 40,
                        language: str = "en",
                        reasoning_model: Optional[str] = None,
                        use_extended_quality: bool = True,
                        quality_thresholds: Optional[dict] = None,
                        target_langs: Optional[set] = None) -> dict:
    """Tries candidate datasets one at a time until either budget_bytes is
    filled or max_candidates_to_try datasets have *actually contributed*
    data. A dataset that gets rejected -- whether pre-download (unsupported
    dtype, gated, doesn't exist -- sample_hf_dataset() returns None) or
    post-download (codegen/run produced zero usable bytes) -- does NOT
    consume one of those max_candidates_to_try slots and is not counted
    toward the quota; the loop just moves on to the next candidate. If the
    initially discovered candidate list runs dry before the quota is met,
    more candidates are pulled in (widening the search) rather than giving
    up early. max_total_considered is an absolute safety ceiling on how
    many datasets we'll ever look at for one category, regardless of
    outcome, so a category with nothing but bad candidates can't loop
    forever."""
    scripts_dir = os.path.join(out_dir, "_generated_scripts")
    logs_dir = os.path.join(out_dir, "_logs")
    os.makedirs(scripts_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    _stage_shared_modules(scripts_dir)

    candidates = discover_candidates(category, limit=discover_limit, language=language)
    log_section(category, f"discovered {_paint(str(len(candidates)), _Ansi.BOLD)} "
                f"candidate dataset(s): {candidates}")

    total_bytes, total_docs = 0, 0
    tried = 0       # datasets that actually contributed data -- gates max_candidates_to_try
    rejected = 0    # datasets skipped/failed and NOT counted toward the quota
    considered = set()
    idx = 0
    widen_limit = discover_limit

    while total_bytes < budget_bytes and tried < max_candidates_to_try:
        if idx >= len(candidates):
            # Ran out of candidates without filling the quota -- widen the
            # discovery search instead of giving up.
            widen_limit *= 2
            more = [c for c in discover_candidates(category, limit=widen_limit, language=language)
                     if c not in considered]
            if not more:
                log_warn(f"[{category}] no more candidate datasets left to try "
                         f"(considered {len(considered)}) -- stopping short of quota")
                break
            candidates.extend(more)

        dataset_id = candidates[idx]
        idx += 1
        if dataset_id in considered:
            continue
        considered.add(dataset_id)
        if len(considered) > max_total_considered:
            log_warn(f"[{category}] hit the {max_total_considered}-dataset safety "
                     f"ceiling -- stopping short of quota")
            break

        configs = discover_hf_configs(dataset_id) or [None]
        sample, config = None, None
        for config in configs:
            log_section(category, f"sampling {_paint(dataset_id, _Ansi.BOLD)} (config={config})...")
            sample = sample_hf_dataset(dataset_id, config)
            if sample is not None:
                break
            log_warn(f"[{category}] {dataset_id} config={config} rejected -- "
                     f"trying next config of this dataset, if any")
        if sample is None:
            log_warn(f"[{category}] {dataset_id} rejected before download -- "
                     f"no config ({configs}) had usable columns -- "
                     f"not counted toward quota, trying next candidate")
            rejected += 1
            continue

        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"{category}_{dataset_id}")
        script_path = os.path.join(scripts_dir, f"{safe_name}.py")
        remaining = budget_bytes - total_bytes

        if reasoning_model and _HAS_REASONING:
            # Reasoning path -- same runtime auto-fix loop as the direct path.
            # A script that compiles but crashes or produces zero data feeds
            # its log tail back into _reasoning_codegen via prior_error for a
            # rewrite, up to _REASONING_MAX_ATTEMPTS total rounds. Before
            # this, the reasoning path was single-shot: a compilable-but-empty
            # script was silently skipped -- exactly the "erroneous code for
            # the first few attempts" failure class we want to self-heal.
            reasoning_log = os.path.join(logs_dir, f"{safe_name}.log")
            reasoning_prior_error: Optional[str] = None
            result = {"actual_bytes": 0, "docs": 0}
            ok = False
            for raft_attempt in range(1, _REASONING_MAX_ATTEMPTS + 1):
                ok = _reasoning_codegen(
                    category=category, mode=mode,
                    dataset_id=dataset_id, config=config,
                    split=sample["split"],
                    columns=sample["columns"], rows=sample["rows"],
                    script_path=script_path,
                    model=reasoning_model,
                    prior_error=reasoning_prior_error,
                )
                if not ok:
                    log_warn(f"[{category}] {dataset_id}: reasoning codegen "
                             f"failed to compile on attempt "
                             f"{raft_attempt}/{_REASONING_MAX_ATTEMPTS}")
                    continue
                result = run_generated_script(
                    script_path, f"{remaining}B", out_dir, category, min_doc_chars,
                    log_path=reasoning_log,
                )
                if result.get("actual_bytes", 0) > 0:
                    break
                log_tail = ""
                if os.path.exists(reasoning_log):
                    with open(reasoning_log, encoding="utf-8") as _lf:
                        log_tail = _lf.read()[-2500:]
                reasoning_prior_error = (
                    f"Script produced no data (reasoning attempt {raft_attempt}). "
                    f"Last output:\n{log_tail}"
                )
                log_warn(f"[{category}] {dataset_id}: reasoning run produced no "
                         f"data on attempt {raft_attempt}/"
                         f"{_REASONING_MAX_ATTEMPTS}, regenerating...")
            if not ok or result.get("actual_bytes", 0) <= 0:
                log_warn(f"[{category}] {dataset_id} reasoning codegen+run "
                         f"exhausted {_REASONING_MAX_ATTEMPTS} attempts -- skipping")
                rejected += 1
                continue
        else:
            result = generate_validate_and_run(
                lambda err: build_hf_codegen_prompt(
                    category, mode, dataset_id, config, sample["split"],
                    sample["columns"], sample["rows"], prior_error=err),
                script_path, f"{remaining}B", out_dir, category, min_doc_chars,
                log_path=os.path.join(logs_dir, f"{safe_name}.log"),
                require_hf_loader=True,
            )
        if result.get("actual_bytes", 0) <= 0:
            log_warn(f"[{category}] {dataset_id} produced no usable data after "
                     f"download -- not counted toward quota, trying next candidate")
            rejected += 1
            continue

        tried += 1
        total_bytes += result.get("actual_bytes", 0)
        total_docs += result.get("docs", 0)
        log_success(f"[{category}] after {dataset_id}: {total_bytes/1024**2:.1f} MB / "
                    f"{budget_bytes/1024**2:.1f} MB, {total_docs} docs total "
                    f"({rejected} rejected so far)")

    # Programmatic extended-quality post-filter (safety net for LLM-generated scripts)
    if use_extended_quality and total_docs > 0:
        _pf_result = post_filter_shards(
            out_dir, category, mode,
            min_doc_chars=min_doc_chars,
            quality_thresholds=quality_thresholds,
            target_langs=target_langs,
        )
        total_docs = _pf_result.get("kept_docs", total_docs)

    return {"target_bytes": budget_bytes, "actual_bytes": total_bytes, "docs": total_docs,
            "candidates_tried": tried, "candidates_rejected": rejected}


def run_category_web(category: str, budget_bytes: int, out_dir: str, mode: str,
                     min_doc_chars: int, raw_headroom: float = 1.4,
                     language: str = "en",
                     reasoning_model: Optional[str] = None,
                     use_extended_quality: bool = True,
                     quality_thresholds: Optional[dict] = None,
                     target_langs: Optional[set] = None) -> dict:
    scripts_dir = os.path.join(out_dir, "_generated_scripts")
    logs_dir = os.path.join(out_dir, "_logs")
    raw_dir = os.path.join(out_dir, "_raw")
    os.makedirs(scripts_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    _stage_shared_modules(scripts_dir)

    raw_path = os.path.join(raw_dir, f"{category}_raw.jsonl")
    raw_budget = int(budget_bytes * raw_headroom)
    if not os.path.exists(raw_path) or os.path.getsize(raw_path) < raw_budget:
        crawl_raw_batch(category, raw_budget, raw_path)
    else:
        log_section(category, f"reusing existing raw batch at {raw_path}")

    sample_rows = sample_raw_batch(raw_path)
    if not sample_rows:
        log_warn(f"[{category}] raw batch is empty -- nothing to process")
        return {"target_bytes": budget_bytes, "actual_bytes": 0, "docs": 0}

    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"{category}_web")
    script_path = os.path.join(scripts_dir, f"{safe_name}.py")

    if reasoning_model and _HAS_REASONING:
        # Reasoning path -- same runtime auto-fix loop as the direct path
        # (see run_category_public for rationale).
        reasoning_log = os.path.join(logs_dir, f"{safe_name}.log")
        reasoning_prior_error: Optional[str] = None
        result = {"actual_bytes": 0, "docs": 0}
        ok = False
        for raft_attempt in range(1, _REASONING_MAX_ATTEMPTS + 1):
            ok = _reasoning_codegen(
                category=category, mode=mode,
                script_path=script_path,
                model=reasoning_model,
                raw_path=raw_path, sample_rows=sample_rows,
                prior_error=reasoning_prior_error,
            )
            if not ok:
                log_warn(f"[{category}] web reasoning codegen failed to compile "
                         f"on attempt {raft_attempt}/{_REASONING_MAX_ATTEMPTS}")
                continue
            result = run_generated_script(
                script_path, f"{budget_bytes}B", out_dir, category, min_doc_chars,
                log_path=reasoning_log,
                extra_args=["--raw-path", raw_path],
            )
            if result.get("actual_bytes", 0) > 0:
                break
            log_tail = ""
            if os.path.exists(reasoning_log):
                with open(reasoning_log, encoding="utf-8") as _lf:
                    log_tail = _lf.read()[-2500:]
            reasoning_prior_error = (
                f"Script produced no data (reasoning attempt {raft_attempt}). "
                f"Last output:\n{log_tail}"
            )
            log_warn(f"[{category}] web reasoning run produced no data on "
                     f"attempt {raft_attempt}/{_REASONING_MAX_ATTEMPTS}, "
                     f"regenerating...")
        if not ok or result.get("actual_bytes", 0) <= 0:
            log_warn(f"[{category}] web reasoning codegen+run exhausted "
                     f"{_REASONING_MAX_ATTEMPTS} attempts -- skipping")
            return {"target_bytes": budget_bytes, "actual_bytes": 0, "docs": 0}
    else:
        result = generate_validate_and_run(
            lambda err: build_web_codegen_prompt(category, mode, raw_path, sample_rows, prior_error=err),
            script_path, f"{budget_bytes}B", out_dir, category, min_doc_chars,
            log_path=os.path.join(logs_dir, f"{safe_name}.log"),
            extra_args=["--raw-path", raw_path],
        )
    result_docs = result.get("docs", 0)
    if use_extended_quality and result_docs > 0:
        _pf_result = post_filter_shards(
            out_dir, category, mode,
            min_doc_chars=min_doc_chars,
            quality_thresholds=quality_thresholds,
            target_langs=target_langs,
        )
        result_docs = _pf_result.get("kept_docs", result_docs)
    return {"target_bytes": budget_bytes, "actual_bytes": result.get("actual_bytes", 0),
            "docs": result_docs}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_size(size_str: str) -> int:
    size_str = size_str.strip().upper()
    for unit, mult in (("GB", 1024**3), ("MB", 1024**2), ("KB", 1024), ("B", 1)):
        if size_str.endswith(unit):
            return int(float(size_str[: -len(unit)]) * mult)
    return int(float(size_str))


def main():
    parser = argparse.ArgumentParser(
        description="Simple discover -> sample -> codegen -> run pipeline "
                    "(public datasets and/or live web crawling).")
    parser.add_argument("--target-size", required=True)
    parser.add_argument("--out-dir", default="./data")
    parser.add_argument("--categories", default="web,knowledge,reasoning,code,math,science")
    parser.add_argument("--mode", choices=list(MODE_SCHEMAS.keys()), default="pretrain")
    parser.add_argument("--min-doc-chars", type=int, default=500)
    parser.add_argument("--public-only", action="store_true",
                        help="Use public HF datasets only (discover+sample+codegen+run). "
                             "Without this flag, does a live web crawl instead.")
    parser.add_argument("--mix", default=None,
                        help="Comma-separated category=fraction, e.g. web=0.5,math=0.5. "
                             "Defaults to an even split across --categories.")
    parser.add_argument("--discover-limit", type=int, default=5,
                        help="[--public-only] How many HF Hub results to pull per search "
                             "keyword when discovering candidate datasets for a category "
                             "(each category has ~3 keywords, so the initial candidate pool "
                             "is roughly 3x this number). Default: 5.")
    parser.add_argument("--max-candidates-to-try", type=int, default=3,
                        help="[--public-only] How many datasets must actually contribute "
                             "usable data before a category is considered done (rejected/"
                             "empty datasets don't count against this). Default: 3.")
    parser.add_argument("--max-total-considered", type=int, default=40,
                        help="[--public-only] Absolute safety ceiling on how many candidate "
                             "datasets will ever be looked at for one category, including "
                             "rejected ones, before giving up on the quota. Default: 40.")
    parser.add_argument("--reasoning-model", default=None,
                        help="Reasoning LLM model (e.g. deepseek-r1:7b, qwq:latest). "
                             "When set, uses LangGraph with step-by-step schema "
                             "analysis instead of the direct Ollama codegen loop. "
                             "Requires: pip install langchain langchain-ollama langgraph")
    parser.add_argument("--language", default="en",
                        help="[--public-only] Comma-separated language codes (e.g. en,zh,de,fr) "
                             "used at dataset discovery time to find HF datasets "
                             "in those languages. Not used for content filtering. "
                             "Default: en.")
    # Extended quality filter CLI args
    parser.add_argument("--no-extended-quality", action="store_true",
                        help="Disable the programmatic extended-quality post-filter pass.")
    parser.add_argument("--max-compression-ratio", type=float, default=0.35,
                        help="Max zlib compression ratio for post-filter (default 0.35)")
    parser.add_argument("--max-line-repetition", type=float, default=0.15,
                        help="Max fraction of duplicate lines for post-filter (default 0.15)")
    parser.add_argument("--max-adjacent-repetition", type=float, default=0.15,
                        help="Max fraction of adjacent near-identical lines for post-filter (default 0.15)")
    parser.add_argument("--min-vocab-diversity", type=float, default=0.15,
                        help="Min unique/total word ratio for post-filter (default 0.15)")
    parser.add_argument("--max-short-line-ratio", type=float, default=0.50,
                        help="Max fraction of short/navigation lines for post-filter (default 0.50)")
    parser.add_argument("--max-flagged-ngram-ratio", type=float, default=0.10,
                        help="Max fraction of lines with flagged patterns for post-filter (default 0.10)")
    parser.add_argument("--target-langs", default=None,
                        help="Comma-separated target languages for post-filter, e.g. en,de (requires fasttext)")
    args = parser.parse_args()

    _env_banner()

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    target_bytes = parse_size(args.target_size)
    if args.mix:
        mix = {}
        for part in args.mix.split(","):
            k, v = part.split("=")
            mix[k.strip()] = float(v)
    else:
        mix = {c: 1.0 / len(categories) for c in categories}

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {"target_bytes": target_bytes, "mode": args.mode,
                "language": args.language, "mix": mix, "categories": {}}

    # Extended quality filter config (used as programmatic post-filter pass)
    use_ext_quality = not args.no_extended_quality
    quality_thresholds = {
        "max_compression_ratio": args.max_compression_ratio,
        "max_line_repetition": args.max_line_repetition,
        "max_adjacent_repetition": args.max_adjacent_repetition,
        "min_vocab_diversity": args.min_vocab_diversity,
        "max_short_line_ratio": args.max_short_line_ratio,
        "max_flagged_ngram_ratio": args.max_flagged_ngram_ratio,
    } if use_ext_quality else None
    target_langs = set(l.strip() for l in args.target_langs.split(",")
                       if l.strip()) if args.target_langs else None

    for category, frac in mix.items():
        budget = int(target_bytes * frac)
        if budget <= 0:
            continue
        log_header(f"[{category}] target {budget/1024**2:.1f} MB "
                   f"({'public datasets' if args.public_only else 'live web crawl'})")
        if args.public_only:
            manifest["categories"][category] = run_category_public(
                category, budget, args.out_dir, args.mode, args.min_doc_chars,
                discover_limit=args.discover_limit,
                max_candidates_to_try=args.max_candidates_to_try,
                max_total_considered=args.max_total_considered,
                language=args.language,
                reasoning_model=args.reasoning_model,
                use_extended_quality=not args.no_extended_quality,
                quality_thresholds=quality_thresholds,
                target_langs=target_langs)
        else:
            manifest["categories"][category] = run_category_web(
                category, budget, args.out_dir, args.mode, args.min_doc_chars,
                language=args.language,
                reasoning_model=args.reasoning_model,
                use_extended_quality=not args.no_extended_quality,
                quality_thresholds=quality_thresholds,
                target_langs=target_langs)

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    total_actual = sum(c["actual_bytes"] for c in manifest["categories"].values())
    log_header(f"Done -- {total_actual/1024**2:.2f} MB across "
               f"{len(manifest['categories'])} categories")
    log_success(f"manifest written to {manifest_path}")
    log_dim(f"generated scripts kept under {os.path.join(args.out_dir, '_generated_scripts')} "
            f"-- re-runs skip regeneration if you rerun the same script directly.")


if __name__ == "__main__":
    main()
