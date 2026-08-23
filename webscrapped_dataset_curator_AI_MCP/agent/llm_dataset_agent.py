#!/usr/bin/env python3
"""
llm_dataset_agent.py

LLM-ONLY dataset curator — a drop-in alternative to `dataset_agent.py` that
produces all records by calling an Ollama-served model instead of scraping
the web. Designed to mirror the public scraper's contract:

  * Modes:           pretrain, sft, grpo, dpo
  * Categories:      web, knowledge, reasoning, code, math, science, ...
  * CLI:             --target-size / --categories / --mode / --concurrency
                     / --mix / --min-doc-chars / --no-llm-judge / --log-file
                     / --quality knobs (same names as the scraper)
  * Outputs:      <out-dir>/<category>/<cat>_NNNNN.jsonl  via ShardWriter
  * Dedup:           ExactDedup + NearDedup from quality.py (shared with
                     the scraper so checkpoints, manifest, and bloom files
                     are interchangeable)
  * Sequence length: per-record chars cap, hard-capped at 16384, never above.

The "URLs" we never fetch are replaced by *synthetic seeds* that the Ollama
planner diversifies (topic, sub-topic, difficulty). Each "fetch" then calls
the LLM again to produce the actual record. The judge pass re-uses the same
schema the scraper enforces, so training pipelines downstream don't change.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

# local helpers shared with the scraper
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality import ExactDedup, NearDedup, RunState, ShardWriter  # type: ignore

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# Hard cap mirrored from hybrid_choice_curator.py — anything above is clamped.
_HARD_SEQUENCE_CAP = 16384

DEFAULT_CATEGORIES = ["web", "knowledge", "reasoning", "code", "math", "science"]

# Mode-specific schemas (kept byte-for-byte compatible with dataset_agent.py
# so downstream pack_* / train_* scripts accept the records as-is).
MODE_PROMPTS = {
    "pretrain": (
        "Write a self-contained encyclopedic prose passage (~{n} words) on "
        "the following topic. Return ONLY JSON: {{\"text\": <str>, "
        "\"title\": <short title>}}. No commentary."
    ),
    "sft": (
        "Produce one high-quality instruction-response pair. "
        "Return ONLY JSON: {{\"prompt\": <instruction>, "
        "\"thinking\": <chain-of-thought or empty string>, "
        "\"answer\": <final answer>}}."
    ),
    "grpo": (
        "Produce one multiple-choice question with a verifiable, short answer. "
        "Return ONLY JSON: {{\"prompt\": <question>, "
        "\"choices\": <list of 3-5 short options>, "
        "\"answer_index\": <int 0..len(choices)-1>, "
        "\"answer\": <correct option text>}}."
    ),
    "dpo": (
        "Produce one instruction with a chosen response (high quality) and a "
        "rejected response (subtly flawed). "
        "Return ONLY JSON: {{\"prompt\": <instruction>, "
        "\"chosen\": <better response>, "
        "\"rejected\": <worse response>}}."
    ),
}

CATEGORY_SEEDS = {
    "web":        "open-domain informational article about {topic}",
    "knowledge":  "factual / encyclopedic entry on {topic}",
    "reasoning":  "logical deduction or analysis question about {topic}",
    "code":       "short programming comprehension or implementation about {topic}",
    "math":       "secondary-school arithmetic word problem about {topic}",
    "science":    "scientific concept explanation or question about {topic}",
}


# ---------------------------------------------------------------------------
# Ollama HTTP helper (httpx, single shared client)
# ---------------------------------------------------------------------------


@dataclass
class OllamaCfg:
    url: str
    model: str
    timeout: float = 90.0
    num_predict: int = 1024
    concurrency: int = 4

class OllamaHTTP:
    """Tiny async wrapper around /api/generate. Self-contained so this
    script can run without langchain/langgraph installed."""

    def __init__(self, cfg: OllamaCfg):
        import httpx  # lazy
        self._cfg = cfg
        self._sem = asyncio.Semaphore(cfg.concurrency)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout),
            limits=httpx.Limits(max_keepalive_connections=cfg.concurrency,
                                 max_connections=cfg.concurrency * 2),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def generate(self, prompt: str, system: Optional[str] = None) -> str:
        import httpx  # noqa
        body = {
            "model": self._cfg.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": self._cfg.num_predict, "temperature": 0.4},
        }
        if system:
            body["system"] = system
        async with self._sem:
            r = await self._client.post(f"{self._cfg.url}/api/generate", json=body)
            r.raise_for_status()
            data = r.json()
        return data.get("response", "")


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def _strip_code_fence(text: str) -> str:
    import re
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def _safe_json(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except Exception:
        pass
    import re
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# CategoryRunner — mirrors the public scraper's per-category state container
# ---------------------------------------------------------------------------


@dataclass
class CategoryConfig:
    name: str
    budget_bytes: int


@dataclass
class CategoryRunner:
    cfg: CategoryConfig
    out_dir: str
    mode: str
    sequence_length: int
    min_doc_chars: int
    use_llm_judge: bool
    ollama: OllamaHTTP
    topic_overrides: dict = field(default_factory=dict)
    use_extended_quality: bool = True
    quality_thresholds: dict = field(default_factory=dict)

    total_bytes: int = 0
    total_docs: int = 0
    total_attempts: int = 0
    total_filtered: int = 0
    total_dup: int = 0
    total_judge_rejected: int = 0

    state: Any = None
    dedup: Any = None
    near_dedup: Any = None
    shard_writer: Any = None
    _used_seeds: set = field(default_factory=set)
    _topic_overrides: dict = field(default_factory=dict)
    _topic_idx: int = 0
    _variant_idx: int = 0

    def __post_init__(self):
        self.state = RunState(os.path.join(self.out_dir, f".run_state_{self.cfg.name}.json"))
        self.dedup = ExactDedup(persist_path=os.path.join(
            self.out_dir, f".exact_dedup_{self.cfg.name}.bloom"))
        self.near_dedup = NearDedup()
        self.shard_writer = ShardWriter(self.out_dir, self.cfg.name)
        self._topic_overrides = self.topic_overrides or {}

    # ------- seed planning (replaces "web search + URL extraction") -------

    def _plan_seeds(self, n: int) -> list[dict]:
        """Generate n unique synthetic seed specs.

        If user passed a topics file mapping category -> [topic, ...], we
        cycle through those topics (with sub-variant suffixes) so the data
        set stays focused on topics the user explicitly named. Otherwise we
        fall back to CATEGORY_SEEDS to keep things generic.
        """
        cat_seed = CATEGORY_SEEDS.get(self.cfg.name, "open question about {topic}")
        seeds: list[dict] = []
        topics = self._topic_overrides.get(self.cfg.name)
        for _ in range(n):
            if topics:
                base = topics[self._topic_idx % len(topics)]
                self._topic_idx += 1
                topic = f"{base} (variant {self._variant_idx})"
                self._variant_idx += 1
            else:
                topic = cat_seed.replace("{topic}", f"core concept {self._topic_idx}")
                self._topic_idx += 1
            key = f"{self.cfg.name}|{topic}".lower()
            if key in self._used_seeds:
                continue
            self._used_seeds.add(key)
            seeds.append({
                "category": self.cfg.name,
                "topic": topic,
                "difficulty": ["easy", "medium", "hard"][len(seeds) % 3],
            })
        return seeds

    # ------- generation -------

    async def _generate_one(self, seed: dict) -> Optional[dict]:
        prompt = MODE_PROMPTS[self.mode].format(n=max(120, self.min_doc_chars // 4))
        user = (
            f"Category: {seed['category']}\n"
            f"Topic:    {seed['topic']}\n"
            f"Difficulty: {seed['difficulty']}\n\n"
            "Hard constraint: combined JSON values MUST be <= "
            f"{self.sequence_length} characters. Stay concise.\n\n"
            "Schema to follow:\n" + prompt + "\n"
        )
        sys_prompt = (
            "You are a dataset writer. Respond with a single JSON object only "
            "no markdown, no commentary."
        )
        raw = await self.ollama.generate(user, system=sys_prompt)
        parsed = _safe_json(_strip_code_fence(raw))
        if not isinstance(parsed, dict):
            return None
        parsed.setdefault("category", seed["category"])
        parsed.setdefault("source", f"ollama:{self.ollama._cfg.model}")
        # normalize: pretrain wants "text"; sft/grpo want prompt/answer
        if self.mode == "pretrain" and "text" not in parsed:
            return None
        if self.mode in ("sft", "grpo") and not (parsed.get("prompt") and parsed.get("answer")):
            return None
        if self.mode == "dpo" and not (parsed.get("prompt") and parsed.get("chosen") and parsed.get("rejected")):
            return None
        return parsed

    # ------- filter / dedup -------

    def _record_chars(self, rec: dict) -> int:
        if self.mode == "pretrain":
            return len(rec.get("text") or "")
        if self.mode == "dpo":
            return len(rec.get("prompt", "")) + len(rec.get("chosen", "")) + len(rec.get("rejected", ""))
        return len(rec.get("prompt", "")) + len(rec.get("answer", "")) + len(rec.get("thinking", ""))

    def _accept(self, rec: dict) -> bool:
        chars = self._record_chars(rec)
        if chars < self.min_doc_chars:
            self.total_filtered += 1
            return False
        if chars > self.sequence_length:
            self.total_filtered += 1
            return False
        # dedup key: pretrain hashes text, others hash prompt
        key = rec.get("text") or rec.get("prompt") or ""
        if self.dedup.is_duplicate(key):
            self.total_dup += 1
            return False
        if self.near_dedup.is_duplicate(key):
            self.total_dup += 1
            return False
        # mark seen
        try:
            self.dedup.mark_seen(key)
        except Exception:
            pass
        try:
            self.near_dedup.mark_seen(key)
        except Exception:
            pass
        return True

    async def _judge(self, rec: dict) -> bool:
        if not self.use_llm_judge:
            return True
        prompt = rec.get("prompt") or rec.get("text", "")
        ans = rec.get("answer") or rec.get("chosen") or ""
        system = "You are a strict quality judge. Reply ONLY 'OK' or 'REJECT <reason>'."
        try:
            resp = await self.ollama.generate(
                f"Decide if this {self.mode} record is high-quality and on-topic.\n\n"
                f"PROMPT: {prompt[:600]}\n\nANSWER: {ans[:600]}\n\nVerdict:",
                system=system,
            )
        except Exception:
            return True
        if resp.strip().upper().startswith("OK"):
            return True
        self.total_judge_rejected += 1
        return False

    # ------- per-category main loop -------

    async def run(self) -> None:
        while self.total_bytes < self.cfg.budget_bytes:
            seeds = self._plan_seeds(8)
            for seed in seeds:
                if self.total_bytes >= self.cfg.budget_bytes:
                    break
                self.total_attempts += 1
                rec = await self._generate_one(seed)
                if rec is None:
                    self.total_filtered += 1
                    continue
                if not self._accept(rec):
                    continue
                if not await self._judge(rec):
                    continue
                self.shard_writer.write(rec)
                self.total_docs += 1
                self.total_bytes += self._record_chars(rec)
                # persist used seeds for RunState compatibility
                self.state.record_query(seed["topic"]) if hasattr(self.state, "record_query") else None
        self.shard_writer.close()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _parse_size(s: str) -> int:
    s = s.strip().lower()
    units = {"kb": 1024, "mb": 1024 * 1024, "gb": 1024 * 1024 * 1024, "b": 1, "": 1}
    for unit, mult in units.items():
        if s.endswith(unit):
            return int(float(s[: -len(unit) or len(s)])) * mult
    return int(float(s))


def _setup_logging(log_file: Optional[str]) -> None:
    import logging
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        root.addHandler(fh)


async def _run_categories(category_configs: list[CategoryConfig],
                          out_dir: str,
                          mode: str,
                          sequence_length: int,
                          min_doc_chars: int,
                          concurrency: int,
                          use_llm_judge: bool,
                          ollama_cfg: OllamaCfg,
                          use_extended_quality: bool,
                          quality_thresholds: dict,
                          topic_overrides: dict) -> None:
    runners = [
        CategoryRunner(
            cfg=cfg,
            out_dir=out_dir,
            mode=mode,
            sequence_length=sequence_length,
            min_doc_chars=min_doc_chars,
            use_llm_judge=use_llm_judge,
            ollama=OllamaHTTP(ollama_cfg),
            topic_overrides=topic_overrides,
            use_extended_quality=use_extended_quality,
            quality_thresholds=quality_thresholds,
        )
        for cfg in category_configs
    ]
    try:
        await asyncio.gather(*(r.run() for r in runners))
    finally:
        for r in runners:
            await r.ollama.aclose()
    for r in runners:
        print(f"[{r.cfg.name}] docs={r.total_docs} bytes={r.total_bytes} "
              f"attempts={r.total_attempts} filtered={r.total_filtered} "
              f"dup={r.total_dup} judge_rej={r.total_judge_rejected}",
              file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(
        description="LLM-only dataset curator (no web scraping).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--target-size", required=True,
                   help="e.g. 500MB, 2GB")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    p.add_argument("--mode", choices=("pretrain", "sft", "grpo", "dpo"),
                   default="pretrain")
    p.add_argument("--model", default="qwen2.5:0.5b",
                   help="Ollama model name (cheapest = fastest)")
    p.add_argument("--ollama-url", default=OLLAMA_URL)
    p.add_argument("--sequence-length", type=int, default=1500,
                   help=f"Per-record char cap; hard-clamped to {_HARD_SEQUENCE_CAP}.")
    p.add_argument("--min-doc-chars", type=int, default=500)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--category-concurrency", type=int, default=2)
    p.add_argument("--no-llm-judge", action="store_true")
    p.add_argument("--mix", default=None,
                   help="budget mix, e.g. web=0.2,knowledge=0.3")
    p.add_argument("--log-file", default=None)
    p.add_argument(
        "--topics-file",
        default=None,
        help=(
            "Path to a JSON file shaped like "
            '{"reasoning": ["logic puzzles", "lateral thinking"], '
            '"math": ["fractions", "probability"]} '
            "(category -> topics list). Categories not in the file use "
            "CATEGORY_SEEDS fallbacks. Each topic is repeated/varied until "
            "the per-category budget is exhausted."
        ),
    )
    p.add_argument(
        "--topics",
        default=None,
        help=(
            "Inline JSON same shape as --topics-file (useful for short lists). "
            "Takes precedence over --topics-file if both are given."
        ),
    )
    args = p.parse_args()

    _setup_logging(args.log_file)

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    target_bytes = _parse_size(args.target_size)
    topic_overrides: dict[str, list[str]] = {}
    if args.topics:
        try:
            topic_overrides = json.loads(args.topics)
        except Exception as e:
            print(f"error: --topics is not valid JSON: {e}", file=sys.stderr)
            sys.exit(2)
    elif args.topics_file:
        with open(args.topics_file, "r", encoding="utf-8") as fh:
            topic_overrides = json.load(fh)
    if args.mix:
        raw_fracs = args.mix.split(",")
        mix = {}
        for raw in raw_fracs:
            if "=" not in raw:
                continue
            k, v = raw.split("=", 1)
            mix[k.strip()] = float(v.strip())
        s = sum(mix.values()) or 1.0
        mix = {k: v / s for k, v in mix.items()}
    else:
        mix = {c: 1.0 / len(categories) for c in categories}

    # enforce hard cap, never above
    sequence_length = min(_HARD_SEQUENCE_CAP, max(64, args.sequence_length))

    category_configs = [
        CategoryConfig(name=c, budget_bytes=int(target_bytes * mix.get(c, 0)))
        for c in categories
    ]
    category_configs = [c for c in category_configs if c.budget_bytes > 0]
    if not category_configs:
        print("error: no categories with positive budget", file=sys.stderr)
        sys.exit(1)

    ollama_cfg = OllamaCfg(
        url=args.ollama_url,
        model=args.model,
        concurrency=args.concurrency,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[llm_dataset_agent] target={args.target_size} mode={args.mode} "
          f"model={args.model} sequence_length={sequence_length} "
          f"categories={[c.cfg.name for c in category_configs]}",
          file=sys.stderr)

    asyncio.run(_run_categories(
        category_configs=category_configs,
        out_dir=args.out_dir,
        mode=args.mode,
        sequence_length=sequence_length,
        min_doc_chars=args.min_doc_chars,
        concurrency=args.concurrency,
        use_llm_judge=not args.no_llm_judge,
        ollama_cfg=ollama_cfg,
        use_extended_quality=True,
        quality_thresholds={},
        topic_overrides=topic_overrides,
    ))


if __name__ == "__main__":
    main()