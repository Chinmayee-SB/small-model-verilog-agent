from __future__ import annotations

import json
import re
import shutil
import ast
import urllib.parse
from pathlib import Path
from typing import Any

import evalTask
from utils import askLLM, extract_code
from wave_tool import waveform_trace_tool
import os



_useragent_list = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
]


def _copy_waveform_attempt(vcd_path: str, attempt_label: str) -> Path | None:
    """Copy the current eval waveform to an attempt-specific VCD file."""

    source = Path(vcd_path)
    if not source.exists() or not source.is_file():
        return None

    target = source.with_name(f"wave_attempt_{attempt_label}.vcd")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _extract_json_block(answer: str, required_keys: tuple[str, ...]) -> dict[str, str]:
    """Extract the last JSON code block containing the requested keys."""

    code_blocks = extract_code(answer)
    parsed: dict[str, str] | None = None

    for block in code_blocks:
        text = block.strip()
        if not (text.startswith("{") and text.endswith("}")):
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and all(key in obj for key in required_keys):
            parsed = {str(k): str(v) for k, v in obj.items()}

    if parsed is None:
        raise ValueError(f"No JSON block found with keys: {required_keys}")

    return parsed


def _extract_section(answer: str, title: str) -> str:
    """Extract a bracketed markdown section such as [Most Likely Root Cause]."""

    pattern = rf"\[{re.escape(title)}\]\s*(.*?)(?=\n\[[^\]\n]+\]|\Z)"
    match = re.search(pattern, answer, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).strip()


def _extract_root_cause(answer: str) -> dict[str, str]:
    """Extract Agent 1's root-cause hypothesis."""

    try:
        hypothesis = _extract_json_block(answer, ("hypothesis_key", "root_cause"))
    except ValueError:
        root_cause = _extract_section(answer, "Most Likely Root Cause") or answer.strip()
        evidence = _extract_section(answer, "Evidence")
        phenomenon = _extract_section(answer, "Semantic Phenomenon")
        facts = _extract_section(answer, "Mismatch Facts")
        hypothesis = {
            "hypothesis_key": _normalize_key(root_cause[:80]),
            "root_cause": root_cause,
            "evidence": evidence or facts or "Unknown",
            "affected_signals": facts or "Unknown",
            "expected_repair_direction": phenomenon or "Unknown",
            "semantic_phenomenon": phenomenon or "Unknown",
            "uncertainty": _extract_section(answer, "Uncertainty") or "Unknown",
        }

    hypothesis.setdefault("evidence", "Unknown")
    hypothesis.setdefault("affected_signals", "Unknown")
    hypothesis.setdefault("expected_repair_direction", "Unknown")
    hypothesis.setdefault("semantic_phenomenon", "Unknown")
    hypothesis.setdefault("uncertainty", "Unknown")
    hypothesis["hypothesis_key"] = _normalize_key(hypothesis["hypothesis_key"])
    return hypothesis


def _extract_repair(answer: str) -> tuple[dict[str, str], str]:
    """Extract Agent 2's repair plan and complete TopModule code."""

    code_blocks = extract_code(answer)
    try:
        plan = _extract_json_block(answer, ("repair_target", "repair_style"))
    except ValueError:
        plan = {
            "repair_target": _extract_section(answer, "Code Region") or "Unknown",
            "repair_style": "minimal_local_edit",
            "edited_region": _extract_section(answer, "Code Region") or "Unknown",
            "expected_effect": _extract_section(answer, "Explanation") or "Unknown",
        }

    new_code: str | None = None

    for block in reversed(code_blocks):
        if "module" in block and "endmodule" in block:
            new_code = block.strip()
            break

    for key in (
        "repair_target",
        "repair_style",
        "edited_region",
        "expected_effect",
    ):
        plan.setdefault(key, "Unknown")
    plan["repair_style"] = _normalize_key(plan["repair_style"])

    if new_code is None:
        raise ValueError("No complete TopModule Verilog code found")

    return plan, new_code


def _normalize_key(text: str) -> str:
    """Normalize LLM-provided canonical labels for stable deduplication."""

    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unknown"


def _normalize_text(text: str) -> str:
    """Normalize free text fields used as fallback dedup keys."""

    return " ".join(str(text).lower().split())


def _functional_log_signature(func_log: str) -> tuple[Any, ...] | None:
    """Extract path-independent mismatch facts from a Verilog-Eval log."""

    output_mismatches = tuple(
        re.findall(
            r"Hint: Output '([^']+)' has (\d+) mismatches\. First mismatch occurred at time (\d+)\.",
            func_log,
        )
    )
    total_match = re.search(
        r"Hint: Total mismatched samples is (\d+) out of (\d+) samples",
        func_log,
    )
    mismatch_match = re.search(r"Mismatches:\s+(\d+)\s+in\s+(\d+)\s+samples", func_log)

    if not output_mismatches and total_match is None and mismatch_match is None:
        return None

    return (
        output_mismatches,
        total_match.groups() if total_match else None,
        mismatch_match.groups() if mismatch_match else None,
    )


def _parse_failure_metrics(func_log: str) -> dict[str, Any]:
    """Parse comparable mismatch facts from a simulator log."""

    output_matches = re.findall(
        r"Hint: Output '([^']+)' has (\d+) mismatches\. First mismatch occurred at time (\d+)\.",
        func_log,
    )
    per_output = {
        name: {"mismatches": int(count), "first_time": int(first_time)}
        for name, count, first_time in output_matches
    }

    total_match = re.search(
        r"Hint: Total mismatched samples is (\d+) out of (\d+) samples",
        func_log,
    )
    mismatch_match = re.search(r"Mismatches:\s+(\d+)\s+in\s+(\d+)\s+samples", func_log)

    total_mismatches: int | None = None
    total_samples: int | None = None
    if total_match:
        total_mismatches = int(total_match.group(1))
        total_samples = int(total_match.group(2))
    elif mismatch_match:
        total_mismatches = int(mismatch_match.group(1))
        total_samples = int(mismatch_match.group(2))
    elif per_output:
        total_mismatches = sum(item["mismatches"] for item in per_output.values())

    first_times = [item["first_time"] for item in per_output.values()]
    first_mismatch_time = min(first_times) if first_times else None

    return {
        "per_output": per_output,
        "total_mismatches": total_mismatches,
        "total_samples": total_samples,
        "first_mismatch_time": first_mismatch_time,
        "signature": _functional_log_signature(func_log),
    }


def _compare_failure_progress(old_func_log: str, new_func_log: str) -> dict[str, Any]:
    """Compare two functional-failure logs and expose steering predicates."""

    old_metrics = _parse_failure_metrics(old_func_log)
    new_metrics = _parse_failure_metrics(new_func_log)
    old_count = old_metrics["total_mismatches"]
    new_count = new_metrics["total_mismatches"]
    old_first = old_metrics["first_mismatch_time"]
    new_first = new_metrics["first_mismatch_time"]
    old_signature = old_metrics["signature"]
    new_signature = new_metrics["signature"]

    count_decreased = (
        old_count is not None and new_count is not None and new_count < old_count
    )
    count_increased = (
        old_count is not None and new_count is not None and new_count > old_count
    )
    first_delayed = (
        old_first is not None and new_first is not None and new_first > old_first
    )
    first_earlier = (
        old_first is not None and new_first is not None and new_first < old_first
    )
    signature_unchanged = (
        old_signature is not None
        and new_signature is not None
        and old_signature == new_signature
    )

    if signature_unchanged:
        label = "unchanged"
    elif count_decreased or first_delayed:
        label = "improved"
    elif count_increased or first_earlier:
        label = "worse"
    else:
        label = "ambiguous"

    return {
        "label": label,
        "failure_signature_unchanged": signature_unchanged,
        "mismatch_count_decreased": count_decreased,
        "mismatch_count_increased": count_increased,
        "first_mismatch_delayed": first_delayed,
        "first_mismatch_earlier": first_earlier,
        "old_metrics": old_metrics,
        "new_metrics": new_metrics,
    }


def _format_rejected_hypotheses(rejected_hypotheses: list[dict[str, str]]) -> str:
    if not rejected_hypotheses:
        return "None"

    lines = []
    for item in rejected_hypotheses[-6:]:
        lines.append(
            f"- {item.get('hypothesis_key', 'unknown')}: "
            f"{item.get('root_cause', item.get('hypothesis', 'Unknown'))}"
        )
    return "\n".join(lines)


def _hypothesis_needs_search(hypothesis: dict[str, str]) -> bool:
    uncertainty = _normalize_text(hypothesis.get("uncertainty", ""))
    return any(word in uncertainty for word in ("high", "unclear", "uncertain"))


def _format_search_results(search_results: list[dict[str, str]]) -> str:
    if not search_results:
        return "None"

    lines = []
    for item in search_results[:6]:
        lines.append(
            f"- query: {item.get('query', '')}\n"
            f"  title: {item.get('title', '')}\n"
            f"  url: {item.get('url', '')}\n"
            f"  snippet: {item.get('snippet', '')}"
        )
    return "\n".join(lines)


def _format_retrieved_knowledge(knowledge_items: list[dict[str, Any]]) -> str:
    if not knowledge_items:
        return "None"

    lines = []
    for item in knowledge_items[-4:]:
        lines.append(
            f"- selected hypothesis: {item.get('selected_hypothesis', 'Unknown')}\n"
            f"  debugging rule: {item.get('debugging_rule', 'Unknown')}\n"
            f"  repair constraints: {item.get('repair_constraints', 'Unknown')}\n"
            f"  evidence: {item.get('supporting_evidence', 'Unknown')}"
        )
    return "\n".join(lines)


def _format_single_agent_history(history: list[dict[str, Any]]) -> str:
    if not history:
        return "None"

    lines = []
    for item in history[-8:]:
        hypothesis = item.get("hypothesis")
        if isinstance(hypothesis, dict):
            hypothesis_key = hypothesis.get("hypothesis_key", "unknown")
            hypothesis_text = hypothesis.get("root_cause", hypothesis.get("hypothesis", "Unknown"))
        else:
            hypothesis_key = str(item.get("hypothesis_key", "unknown"))
            hypothesis_text = str(item.get("hypothesis", "Unknown"))
        repair_plan = item.get("repair_plan")
        if isinstance(repair_plan, dict):
            repair_target = repair_plan.get("repair_target", "Unknown")
            repair_style = repair_plan.get("repair_style", "Unknown")
        else:
            repair_target = str(item.get("repair_target", "Unknown"))
            repair_style = str(item.get("repair_style", "Unknown"))
        lines.append(
            f"- attempt {item.get('attempt_id', '?')}: status={item.get('status', 'unknown')}; "
            f"hypothesis={hypothesis_key}; target={repair_target}; style={repair_style}; "
            f"result={item.get('actual_result', item.get('comparison', 'Unknown'))}\n"
            f"  hypothesis text: {hypothesis_text}"
        )

    lines.append(
        "Use these constraints before generating the next repair: do not repeat "
        "root-cause hypotheses or equivalent repair targets that were rejected, "
        "and preserve a hypothesis only when the waveform evidence still supports it."
    )
    return "\n".join(lines)


def _build_single_agent_prompt(
    *,
    spec: str,
    current_code: str,
    current_func_log: str,
    current_wave_message: str,
    history: list[dict[str, Any]],
    fixed_context: str = "",
) -> str:
    extra_context = f"\n[Fixed verification context]\n{fixed_context}\n" if fixed_context else ""
    return f"""
You are a Verilog RTL designer debugging a failing design.

[Design specification]
{spec}

{extra_context}
[Current Verilog code]
```verilog
{current_code}
```

[Current simulation log]
{current_func_log}

[Current waveform trace]
{current_wave_message}

[Previous debugging trajectory]
{_format_single_agent_history(history)}

[Task]
First identify one root-cause hypothesis from the simulation log and waveform
trace, then provide a corrected complete Verilog module.

[Output format]
Return exactly two code blocks.

The first code block must be valid JSON:
```json
{{
  "hypothesis_key": "short_snake_case_canonical_label",
  "hypothesis": "...",
  "repair_target": "...",
  "repair_style": "short_snake_case_repair_style",
  "edited_region": "...",
  "expected_effect": "..."
}}
```

The `hypothesis_key` must be a stable canonical label for the root-cause
hypothesis. Use the same `hypothesis_key` for semantically equivalent
hypotheses even if the wording changes.

The second code block must be the complete Verilog code:
```verilog
module TopModule ...
endmodule
```

[Constraints]
- Use standard Verilog-2005 only.
- Do not use SystemVerilog constructs: logic, always_ff, always_comb, int in for-loop headers, typedef, enum, struct, interface.
- Declare all reg, wire, and integer variables at module scope before any always block.
- Use reg for procedurally assigned signals and wire for continuous assignments.
- Use ASCII characters only.
- Do not include testbench code.
"""


def _extract_single_agent_repair(answer: str) -> tuple[dict[str, str], dict[str, str], str]:
    code_blocks = extract_code(answer)
    try:
        plan = _extract_json_block(
            answer,
            ("hypothesis_key", "hypothesis", "repair_target", "repair_style"),
        )
    except ValueError:
        hypothesis_text = _extract_section(answer, "Most Likely Root Cause") or answer.strip()
        plan = {
            "hypothesis_key": _normalize_key(hypothesis_text[:80]),
            "hypothesis": hypothesis_text,
            "repair_target": _extract_section(answer, "Code Region") or "Unknown",
            "repair_style": "minimal_local_edit",
            "edited_region": _extract_section(answer, "Code Region") or "Unknown",
            "expected_effect": _extract_section(answer, "Explanation") or "Unknown",
        }

    for key in (
        "hypothesis_key",
        "hypothesis",
        "repair_target",
        "repair_style",
        "edited_region",
        "expected_effect",
    ):
        plan.setdefault(key, "Unknown")
    plan["hypothesis_key"] = _normalize_key(plan["hypothesis_key"])
    plan["repair_style"] = _normalize_key(plan["repair_style"])

    new_code: str | None = None
    for block in reversed(code_blocks):
        if "module" in block and "endmodule" in block:
            new_code = block.strip()
            break
    if new_code is None:
        raise ValueError("No complete Verilog module found")

    hypothesis = {
        "hypothesis_key": plan["hypothesis_key"],
        "root_cause": plan["hypothesis"],
        "evidence": plan.get("expected_effect", "Unknown"),
        "affected_signals": plan.get("repair_target", "Unknown"),
        "expected_repair_direction": plan.get("expected_effect", "Unknown"),
        "semantic_phenomenon": plan["hypothesis"],
        "uncertainty": "single_agent_ablation",
    }
    repair_plan = {
        "repair_target": plan["repair_target"],
        "repair_style": plan["repair_style"],
        "edited_region": plan["edited_region"],
        "expected_effect": plan["expected_effect"],
    }
    return hypothesis, repair_plan, new_code


def _build_search_query_prompt(
    hypothesis: dict[str, str],
    current_func_log: str,
    current_wave_message: str,
    rejected_hypotheses: list[dict[str, str]],
    feedback: str,
) -> str:
    return f"""
You are a search planning agent for RTL waveform debugging.

Generate targeted web search queries for the mismatch semantic phenomenon.
Do not search for the exact benchmark or task name. Search for general RTL /
Verilog debugging knowledge that explains this kind of waveform behavior.

[Semantic phenomenon]
{hypothesis.get("semantic_phenomenon", "Unknown")}

[Current root-cause hypothesis]
{hypothesis.get("root_cause", "Unknown")}

[Current evidence]
{hypothesis.get("evidence", "Unknown")}

[Simulation log]
{current_func_log}

[Waveform trace]
{current_wave_message}

[Rejected hypotheses]
{_format_rejected_hypotheses(rejected_hypotheses)}

[Previous repair feedback]
{feedback or "None"}

Return exactly one JSON code block:
```json
{{
  "queries": [
    "Verilog ...",
    "RTL ..."
  ],
  "search_reason": "..."
}}
```

Rules:
- Produce 2 or 3 queries.
- Include the semantic phenomenon, likely RTL mechanism, and Verilog/SystemVerilog terms.
- Prefer queries useful for debugging, not generic tutorials.
- Prefer sources such as StackOverflow, Electronics StackExchange, Verification Academy,
  VerilogPro, ChipVerify, Nandland, ZipCPU, or vendor/forum debug discussions.
- Avoid queries about STA timing constraints, FPGA course ads, paid tutorials, or generic HDL courses.
- Add terms like "simulation mismatch", "RTL bug", "nonblocking assignment",
  "enable signal", "stale register", "one cycle delayed", or "inferred latch"
  when they match the observed semantic phenomenon.
"""


def _extract_search_queries(answer: str, fallback: str) -> list[str]:
    try:
        obj = _extract_json_block(answer, ("queries",))
        raw_queries = obj.get("queries", "")
        if isinstance(raw_queries, str):
            try:
                parsed = json.loads(raw_queries)
                if isinstance(parsed, list):
                    return [str(item) for item in parsed if str(item).strip()]
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(raw_queries)
                    if isinstance(parsed, list):
                        return [str(item) for item in parsed if str(item).strip()]
                except (ValueError, SyntaxError):
                    pass
                return [
                    line.strip(" -\t")
                    for line in raw_queries.splitlines()
                    if line.strip(" -\t")
                ]
    except ValueError:
        pass

    code_blocks = extract_code(answer)
    for block in code_blocks:
        lines = [line.strip(" -\t") for line in block.splitlines()]
        queries = [line for line in lines if line]
        if queries:
            return queries[:3]

    return [fallback]


def _is_low_quality_search_result(url: str, title: str, snippet: str = "") -> bool:
    parsed = urllib.parse.urlparse(url)
    netloc = parsed.netloc.lower()
    path = parsed.path.lower()
    text = _normalize_text(f"{title} {snippet} {url}")

    if not url.startswith("http"):
        return True
    if netloc.endswith("duckduckgo.com") or netloc.endswith("bing.com") or netloc.endswith("google.com"):
        return True
    if any(token in path for token in ("/aclick", "/y.js", "/ads", "/ad/")):
        return True
    if any(token in text for token in ("udemy", "course", "courses that never go stale", "coupon")):
        return True
    if "timing constraints" in text or "input and output delay" in text:
        return True
    return False


def _result_score(url: str, title: str, snippet: str = "") -> int:
    netloc = urllib.parse.urlparse(url).netloc.lower()
    text = _normalize_text(f"{title} {snippet} {url}")
    score = 0
    preferred_domains = (
        "stackoverflow.com",
        "electronics.stackexchange.com",
        "verificationacademy.com",
        "verilogpro.com",
        "chipverify.com",
        "nandland.com",
        "zipcpu.com",
        "01signal.com",
    )
    if any(domain in netloc for domain in preferred_domains):
        score += 5
    for token in (
        "verilog",
        "systemverilog",
        "rtl",
        "simulation mismatch",
        "nonblocking",
        "blocking assignment",
        "enable signal",
        "inferred latch",
        "one cycle",
        "stale",
        "register",
        "fsm",
    ):
        if token in text:
            score += 1
    return score


def _clean_search_results(results: list[dict[str, str]], num_results: int) -> list[dict[str, str]]:
    seen: set[str] = set()
    kept: list[dict[str, str]] = []
    for item in results:
        url = item.get("url", "")
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        if url in seen or _is_low_quality_search_result(url, title, snippet):
            continue
        seen.add(url)
        kept.append(item)

    kept.sort(
        key=lambda item: _result_score(
            item.get("url", ""),
            item.get("title", ""),
            item.get("snippet", ""),
        ),
        reverse=True,
    )
    return kept[:num_results]


def _online_search(query: str, num_results: int = 3, timeout: int = 8) -> list[dict[str, str]]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        return [
            {
                "query": query,
                "title": "duckduckgo_search is not installed",
                "url": "",
                "snippet": f"{type(exc).__name__}: {exc}",
            }
        ]

    try:
        raw_results = DDGS().text(query, max_results=max(num_results * 4, 8))
    except Exception as exc:  # noqa: BLE001
        return [
            {
                "query": query,
                "title": "DuckDuckGo search failed",
                "url": "",
                "snippet": f"{type(exc).__name__}: {exc}",
            }
        ]

    results: list[dict[str, str]] = []
    for item in raw_results or []:
        url = str(item.get("href") or item.get("url") or "")
        title = str(item.get("title") or "")
        snippet = str(item.get("body") or item.get("snippet") or "")
        if not url and item.get("link"):
            url = str(item["link"])
        results.append(
            {
                "query": query,
                "title": title,
                "url": url,
                "snippet": snippet,
            }
        )

    cleaned = _clean_search_results(results, num_results)
    if cleaned:
        return cleaned

    return [
        {
            "query": query,
            "title": "No parsed search results",
            "url": "",
            "snippet": "duckduckgo_search returned no usable results after filtering.",
        }
    ]


def _retrieve_debugging_knowledge(queries: list[str]) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for query in queries[:3]:
        results.extend(_online_search(query, num_results=2))
    return results


def _build_hypothesis_rerank_prompt(
    hypothesis: dict[str, str],
    search_results: list[dict[str, str]],
    rejected_hypotheses: list[dict[str, str]],
) -> str:
    return f"""
You are an RTL debugging knowledge synthesis and hypothesis re-ranking agent.

Use the retrieved web search results to refine the root-cause hypothesis and
produce constraints for the repair agent. Do not write Verilog code.

[Current semantic phenomenon]
{hypothesis.get("semantic_phenomenon", "Unknown")}

[Current hypothesis]
{hypothesis.get("root_cause", "Unknown")}

[Current evidence]
{hypothesis.get("evidence", "Unknown")}

[Rejected hypotheses]
{_format_rejected_hypotheses(rejected_hypotheses)}

[Retrieved search results]
{_format_search_results(search_results)}

Return exactly one JSON code block:
```json
{{
  "selected_hypothesis": "...",
  "debugging_rule": "...",
  "supporting_evidence": "...",
  "repair_constraints": [
    "ONLY modify ...",
    "Do not ..."
  ],
  "uncertainty": "low|medium|high"
}}
```

Rules:
- Prefer hypotheses that explain the observed waveform semantic phenomenon.
- Do not select a rejected hypothesis unless search results provide a clear new reason.
- Make repair constraints narrow and actionable.
"""


def _rerank_hypothesis_with_knowledge(
    hypothesis: dict[str, str],
    search_results: list[dict[str, str]],
    rejected_hypotheses: list[dict[str, str]],
    mymodel: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    prompt = _build_hypothesis_rerank_prompt(
        hypothesis=hypothesis,
        search_results=search_results,
        rejected_hypotheses=rejected_hypotheses,
    )
    print(prompt)
    answer = askLLM(prompt, mymodel)
    print("Hypothesis re-rank result:")
    print(answer)

    try:
        knowledge = _extract_json_block(
            answer,
            ("selected_hypothesis", "debugging_rule", "repair_constraints"),
        )
    except ValueError:
        knowledge = {
            "selected_hypothesis": hypothesis.get("root_cause", "Unknown"),
            "debugging_rule": answer,
            "supporting_evidence": "Search result synthesis was not returned as JSON.",
            "repair_constraints": "Use a minimal repair consistent with the current hypothesis.",
            "uncertainty": hypothesis.get("uncertainty", "Unknown"),
        }

    updated = dict(hypothesis)
    updated["root_cause"] = str(knowledge.get("selected_hypothesis", updated["root_cause"]))
    updated["hypothesis_key"] = _normalize_key(updated["root_cause"][:80])
    updated["evidence"] = str(knowledge.get("supporting_evidence", updated.get("evidence", "")))
    updated["expected_repair_direction"] = str(
        knowledge.get("repair_constraints", updated.get("expected_repair_direction", ""))
    )
    updated["uncertainty"] = str(knowledge.get("uncertainty", updated.get("uncertainty", "")))
    return updated, knowledge


def _search_and_rerank_hypothesis(
    hypothesis: dict[str, str],
    current_func_log: str,
    current_wave_message: str,
    rejected_hypotheses: list[dict[str, str]],
    feedback: str,
    mymodel: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    fallback_query = (
        "Verilog RTL debugging "
        + hypothesis.get("semantic_phenomenon", hypothesis.get("root_cause", "mismatch"))
    )
    query_prompt = _build_search_query_prompt(
        hypothesis=hypothesis,
        current_func_log=current_func_log,
        current_wave_message=current_wave_message,
        rejected_hypotheses=rejected_hypotheses,
        feedback=feedback,
    )
    print(query_prompt)
    query_answer = askLLM(query_prompt, mymodel)
    print("Search query planner result:")
    print(query_answer)

    queries = _extract_search_queries(query_answer, fallback=fallback_query)[:3]
    search_results = _retrieve_debugging_knowledge(queries)
    updated, knowledge = _rerank_hypothesis_with_knowledge(
        hypothesis=hypothesis,
        search_results=search_results,
        rejected_hypotheses=rejected_hypotheses,
        mymodel=mymodel,
    )
    knowledge["queries"] = queries
    knowledge["search_results"] = search_results
    return updated, knowledge


def _build_root_cause_prompt(
    spec: str,
    current_code: str,
    current_func_log: str,
    current_wave_message: str,
    rejected_hypotheses: list[dict[str, str]],
    feedback: str,
    fixed_context: str = "",
) -> str:
    return f"""
You are Agent 1, an RTL mismatch semantic analysis agent.

Your task is to analyze a mismatch table and infer the most likely root cause
in natural language.
Do NOT modify the RTL code.
Do NOT list many candidate causes.
Do NOT choose from a fixed checklist.
You should independently infer the cause from the evidence.

The outer debug loop will use your single diagnosis to ask a separate repair
agent for code changes. If previous repair feedback says a hypothesis was
rejected, infer a different root cause unless the current waveform evidence
strongly supports revisiting it.

Input:
1. Module specification
2. RTL code
3. Mismatch table or waveform trace
4. Optional AST / signal dependency / dataflow information
5. Optional simulation log

[Module specification]
{spec}

[RTL code]
```verilog
{current_code}
```

[Mismatch table / waveform trace]
{current_wave_message}

[Optional simulation log]
{current_func_log}

[Rejected root-cause hypotheses]
{_format_rejected_hypotheses(rejected_hypotheses)}

[Previous repair feedback]
{feedback or "None"}

[Verification contract]
{fixed_context or "None"}

Your analysis should follow this process:

Step 1: Extract mismatch facts
Identify:
- mismatched output signal
- first mismatch time
- mismatch count
- whether the mismatch is persistent, intermittent, delayed, inverted, stuck,
  shifted, condition-specific, or related to reset/clock behavior
- representative rows showing expected vs actual values

Step 2: Convert facts into semantic phenomenon
Describe what the mismatch means at the behavior level.
For example:
- the output fails to assert under a specific input condition
- the output updates one cycle later than expected
- the output is correct for some branches but wrong for one branch
- the output keeps an old value instead of recomputing
- the output has the right structure but wrong bit position

Step 3: Infer the most likely root cause
Think freely from the observed behavior, RTL code, and signal dependencies.
Do not rely on a predefined list.
You may consider common RTL bug types only as inspiration, not as options to
select from.

Step 4: Give one primary diagnosis
Give only one main root-cause hypothesis.
If uncertainty is high, mention uncertainty briefly, but still choose the most
likely explanation.

Output format:

[Mismatch Facts]
- First mismatch time:
- Mismatched signal:
- Mismatch pattern:
- Representative evidence:

[Semantic Phenomenon]
Describe the high-level behavior implied by the mismatch.

[Most Likely Root Cause]
State one primary root cause.
Explain why this cause best explains the observed mismatch.

[Evidence]
List the key evidence supporting this diagnosis.

[Uncertainty]
Briefly state what information could change this diagnosis.

[Constraints]
- Do not repeat a rejected hypothesis unless the current waveform gives new evidence for it.
- Ground the hypothesis in the mismatch table, simulation log, and RTL code.
- Choose one root cause only.
- Do not include corrected Verilog code.
"""


def _build_repair_prompt(
    spec: str,
    current_code: str,
    current_func_log: str,
    current_wave_message: str,
    hypothesis: dict[str, str],
    feedback: str,
    retrieved_knowledge: list[dict[str, Any]],
    fixed_context: str = "",
) -> str:
    return f"""
You are Agent 2, an RTL repair agent.

Your task is to modify the Verilog code based on the root-cause analysis. You
must make the smallest possible change that fixes the mismatch while preserving
the intended module behavior.

The outer debug loop will evaluate your patch. If earlier feedback says the
previous repair improved the mismatch, refine the same root-cause direction. If
feedback says syntax failed, fix the implementation style while preserving the
same diagnosis.

Input:
1. DUT module specification
2. Original RTL code
3. Mismatch table or waveform trace
4. Root-cause analysis from Agent 1
5. Optional AST / dataflow / suspicious code region

[DUT module specification]
{spec}

[Original RTL code]
```verilog
{current_code}
```

[Mismatch table / waveform trace]
{current_wave_message}

[Optional simulation log]
{current_func_log}

[Root-cause analysis from Agent 1]
Hypothesis key: {hypothesis.get("hypothesis_key", "unknown")}
Root cause: {hypothesis.get("root_cause", "Unknown")}
Evidence: {hypothesis.get("evidence", "Unknown")}
Affected signals: {hypothesis.get("affected_signals", "Unknown")}
Expected repair direction: {hypothesis.get("expected_repair_direction", "Unknown")}

[Repair feedback]
{feedback or "None"}

[Retrieved debugging knowledge and repair constraints]
{_format_retrieved_knowledge(retrieved_knowledge)}

[Verification contract]
{fixed_context or "None"}

Repair rules:
- Do not rewrite the entire module unless necessary.
- Prefer minimal local edits.
- Preserve module name, port names, and interface.
- Do not change the testbench.
- Do not add delays, force statements, or simulation-only hacks.
- Do not overfit to only the shown mismatch rows.
- If the bug is combinational, ensure all outputs are assigned in all paths.
- If the bug is sequential, check reset, clock edge, and one-cycle latency.
- If the bug is Boolean logic, modify only the suspicious expression.
- If the bug is bit slicing or concatenation, verify bit width and bit order.
- If multiple candidate fixes exist, choose the one best supported by the evidence.

Reasoning process:

Step 1: Restate the most likely root cause
Use Agent 1's conclusion, but verify it against the RTL code.

Step 2: Locate the exact code region
Identify the line/block/expression that should be changed.

Step 3: Generate a minimal patch
Modify only the necessary code.

Step 4: Explain why the patch should fix the mismatch
Connect the patch to the semantic phenomenon:
- delayed output
- inverted output
- stuck-at value
- wrong branch
- wrong condition
- wrong bit selection
- missing assignment

Step 5: Self-check
Before final answer, check:
- Does the patch preserve the module interface?
- Does every combinational output have a value?
- Are bit widths consistent?
- Does the fix match the timing semantics?
- Is the change minimal?

Output format:

[Root Cause Used]
Briefly state the selected root cause.

[Code Region]
Describe the suspicious original code region.

[Patch]
Provide the corrected complete Verilog code in one fenced Verilog block:
```verilog
module <required module name> ...
endmodule
```

[Explanation]
Explain why this patch fixes the mismatch.

[Self-Check]
- Interface preserved:
- Minimal edit:
- Bit width checked:
- Timing checked:
- No testbench overfitting:

[Additional constraints]
- Use standard Verilog-2005 only.
- Do not use SystemVerilog constructs: logic, always_ff, always_comb, int in for-loop headers, typedef, enum, struct, interface.
- Declare all reg, wire, integer variables at module scope before any always block.
- Use reg for procedurally assigned signals and wire for continuous assignments.
- Use ASCII characters only.
- Do not include testbench code.
- If retrieved knowledge provides repair constraints, follow them unless they contradict the specification or waveform evidence.
"""


def _build_semantic_compare_prompt(
    old_wave_message: str,
    new_wave_message: str,
    hypothesis: dict[str, str],
    comparison: dict[str, Any],
) -> str:
    return f"""
You are a waveform semantic judge for Verilog RTL debugging.

[Root-cause hypothesis]
```json
{json.dumps(hypothesis, ensure_ascii=False, indent=2)}
```

[Numeric comparison]
```json
{json.dumps(comparison, ensure_ascii=False, indent=2, default=str)}
```

[Previous waveform trace]
{old_wave_message}

[New waveform trace]
{new_wave_message}

[Task]
Decide whether the waveform semantic pattern supports keeping the current
hypothesis for another refined repair, contradicts it, or is unclear.

Return exactly one JSON code block:
```json
{{
  "verdict": "supports_hypothesis|contradicts_hypothesis|unclear",
  "reason": "..."
}}
```
"""


def _eval_candidate(
    benchmark: str,
    design: str,
    result_code_path: str,
    code: str,
) -> tuple[int, int, str, str]:
    if benchmark == "verilogEval":
        return evalTask.evalTaskVerilogeval(design, result_code_path, code)
    if benchmark == "RTLLM2":
        return evalTask.evalTaskRtllm2Wave(design, result_code_path, code)
    if benchmark in ("VDB_DEV", "VDB_BUILD"):
        return evalTask.evalTaskVdbDevWave(design, result_code_path, code, benchmark)
    if benchmark == "RTLLM":
        return evalTask.evalTaskRtllm(design, result_code_path, code)
    if benchmark == "realbench_module":
        return evalTask.evalTaskRealbenchModule(design, result_code_path, code)
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def wave_debugging(
    benchmark: str,
    design: str,
    spec: str,
    code: str,
    result_code_path: str,
    func_log: str,
    vcd_path: str,
    trace_level: int,
    mymodel: str,
    max_iteration: int = 10,
    fixed_context: str = "",
    previous_debug_history: list[dict[str, Any]] | None = None,
    use_semantic_evidence: bool = True,
    use_wave_memory: bool = True,
    use_online_research: bool = True,
) -> tuple[str, int, int, list[dict[str, Any]]]:
    """Debug a functional mismatch with two specialized LLM agents.

    Agent 1 proposes a root cause. Agent 2 proposes the repair. This function
    remains the deterministic orchestrator: it evaluates patches, compares the
    failure signature, keeps or rejects hypotheses, and rolls back worse patches.
    """

    iteration = 0
    debug_history: list[dict[str, Any]] = []
    prior_history = list(previous_debug_history or []) if use_wave_memory else []
    rejected_hypotheses: list[dict[str, str]] = [
        item["hypothesis"]
        for item in prior_history
        if item.get("status") in {"rejected", "worse_rollback"}
        and isinstance(item.get("hypothesis"), dict)
    ]
    retrieved_knowledge: list[dict[str, Any]] = []
    current_hypothesis: dict[str, str] | None = None
    repair_feedback = ""
    force_search_next = False
    if prior_history:
        prior_summary = []
        for item in prior_history[-8:]:
            prior_summary.append(
                {
                    "status": item.get("status"),
                    "hypothesis": item.get("hypothesis"),
                    "repair_plan": item.get("repair_plan"),
                    "actual_result": item.get("actual_result"),
                    "comparison": item.get("comparison"),
                }
            )
        repair_feedback = (
            "This is a continuation of an earlier wave-debug call for the same "
            "RTL and failure signature. Do not repeat the same root causes or "
            "repairs. Previous attempts:\n"
            + json.dumps(
                prior_summary,
                ensure_ascii=False,
                default=str,
            )
        )
        force_search_next = True
    current_code = code
    current_func_log = func_log
    current_vcd_path = _copy_waveform_attempt(vcd_path, "initial") or Path(vcd_path)
    current_wave_message = waveform_trace_tool(
        benchmark,
        design,
        current_code,
        current_func_log,
        current_vcd_path,
        trace_level,
    )

    while iteration < max_iteration:
        iteration += 1

        if current_hypothesis is None:
            root_prompt = _build_root_cause_prompt(
                spec=spec,
                current_code=current_code,
                current_func_log=current_func_log,
                current_wave_message=current_wave_message,
                rejected_hypotheses=(rejected_hypotheses if use_wave_memory else []),
                feedback=(repair_feedback if use_wave_memory else ""),
                fixed_context=fixed_context,
            )
            print(root_prompt)
            root_answer = askLLM(root_prompt, mymodel)
            print("Root-cause agent result:")
            print(root_answer)
            current_hypothesis = _extract_root_cause(root_answer)
            if use_online_research and (
                force_search_next or _hypothesis_needs_search(current_hypothesis)
            ):
                current_hypothesis, knowledge = _search_and_rerank_hypothesis(
                    hypothesis=current_hypothesis,
                    current_func_log=current_func_log,
                    current_wave_message=current_wave_message,
                    rejected_hypotheses=(rejected_hypotheses if use_wave_memory else []),
                    feedback=(repair_feedback if use_wave_memory else ""),
                    mymodel=mymodel,
                )
                retrieved_knowledge.append(knowledge)
                force_search_next = False
            repair_feedback = "Use this newly proposed root cause for the first repair."

        baseline_code = current_code
        baseline_func_log = current_func_log
        baseline_wave_message = current_wave_message
        baseline_vcd_path = current_vcd_path

        repair_hypothesis = current_hypothesis
        if not use_semantic_evidence:
            repair_hypothesis = {
                "hypothesis_key": "withheld_for_ablation",
                "root_cause": "Structured diagnosis withheld for this ablation.",
                "affected_signals": "Infer from the raw mismatch log and waveform.",
                "expected_repair_direction": "Infer from the raw evidence.",
                "semantic_phenomenon": "Structured semantic evidence unavailable.",
            }
        repair_prompt = _build_repair_prompt(
            spec=spec,
            current_code=current_code,
            current_func_log=current_func_log,
            current_wave_message=current_wave_message,
            hypothesis=repair_hypothesis,
            feedback=(repair_feedback if use_wave_memory else ""),
            retrieved_knowledge=retrieved_knowledge,
            fixed_context=fixed_context,
        )
        print(repair_prompt)
        repair_answer = askLLM(repair_prompt, mymodel)
        print("Repair agent result:")
        print(repair_answer)

        repair_plan, new_code = _extract_repair(repair_answer)
        syntax_success, func_success, syn_log, new_func_log = _eval_candidate(
            benchmark,
            design,
            result_code_path,
            new_code,
        )
        attempt_vcd_path = _copy_waveform_attempt(vcd_path, str(iteration))

        if syntax_success == 0:
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": current_hypothesis,
                    "repair_plan": repair_plan,
                    "status": "syntax_invalid",
                    "actual_result": syn_log,
                }
            )
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            repair_feedback = (
                "The previous repair did not compile. Fix the syntax while "
                f"preserving the same root-cause hypothesis.\n{syn_log}"
            )
            continue

        if func_success == 1:
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": current_hypothesis,
                    "repair_plan": repair_plan,
                    "status": "accepted",
                    "actual_result": "Functional simulation passed.",
                }
            )
            return new_code, func_success, iteration, debug_history

        comparison = _compare_failure_progress(baseline_func_log, new_func_log)

        if comparison["failure_signature_unchanged"]:
            rejected_hypotheses.append(current_hypothesis)
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": current_hypothesis,
                    "repair_plan": repair_plan,
                    "status": "rejected",
                    "comparison": comparison,
                    "actual_result": "Failure signature unchanged; reject previous hypothesis.",
                }
            )
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            current_hypothesis = None
            force_search_next = True
            repair_feedback = (
                "The previous hypothesis was rejected because the failure "
                "signature was unchanged. Search for an alternative mismatch "
                "semantic explanation before proposing the next root cause."
            )
            continue

        if comparison["mismatch_count_decreased"] or comparison["first_mismatch_delayed"]:
            current_code = new_code
            current_func_log = new_func_log
            if attempt_vcd_path is not None:
                current_vcd_path = attempt_vcd_path
            current_wave_message = waveform_trace_tool(
                benchmark,
                design,
                current_code,
                current_func_log,
                current_vcd_path,
                trace_level,
            )
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": current_hypothesis,
                    "repair_plan": repair_plan,
                    "status": "improved_keep_hypothesis",
                    "comparison": comparison,
                    "actual_result": (
                        "Mismatch count decreased or first mismatch was delayed; "
                        "keep hypothesis and ask Agent 2 for refined repair."
                    ),
                }
            )
            repair_feedback = (
                "The previous repair improved the failing behavior. Keep the "
                "same root-cause hypothesis and refine the repair. Comparison:\n"
                f"{json.dumps(comparison, ensure_ascii=False, default=str)}"
            )
            continue

        if comparison["mismatch_count_increased"] or comparison["first_mismatch_earlier"]:
            rejected_hypotheses.append(current_hypothesis)
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": current_hypothesis,
                    "repair_plan": repair_plan,
                    "status": "worse_rollback",
                    "comparison": comparison,
                    "actual_result": (
                        "Mismatch count increased or first mismatch was earlier; "
                        "rollback patch and ask Agent 1 for a new root cause."
                    ),
                }
            )
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            current_hypothesis = None
            force_search_next = True
            repair_feedback = (
                "The previous repair made the failure worse, so it was rolled "
                "back. Search for a different root cause before repairing again."
            )
            continue

        new_vcd_path = attempt_vcd_path or Path(vcd_path)
        new_wave_message = waveform_trace_tool(
            benchmark,
            design,
            new_code,
            new_func_log,
            new_vcd_path,
            trace_level,
        )
        attempted_hypothesis = current_hypothesis
        semantic_prompt = _build_semantic_compare_prompt(
            old_wave_message=baseline_wave_message,
            new_wave_message=new_wave_message,
            hypothesis=attempted_hypothesis,
            comparison=comparison,
        )
        print(semantic_prompt)
        semantic_answer = askLLM(semantic_prompt, mymodel)
        print("Waveform semantic comparison result:")
        print(semantic_answer)
        semantic_result = _extract_json_block(semantic_answer, ("verdict", "reason"))
        verdict = _normalize_key(semantic_result.get("verdict", "unclear"))

        if verdict == "supports_hypothesis":
            current_code = new_code
            current_func_log = new_func_log
            current_vcd_path = new_vcd_path
            current_wave_message = new_wave_message
            status = "semantic_keep_hypothesis"
            repair_feedback = (
                "Numeric progress was ambiguous, but waveform semantic comparison "
                "supports the hypothesis. Refine the same repair direction. "
                f"Semantic reason: {semantic_result.get('reason', 'Unknown')}"
            )
        else:
            rejected_hypotheses.append(attempted_hypothesis)
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            current_hypothesis = None
            status = "semantic_reject_or_unclear"
            force_search_next = True
            repair_feedback = (
                "Numeric progress was ambiguous and waveform semantic comparison "
                "did not support the hypothesis. Search for a different root cause. "
                f"Semantic reason: {semantic_result.get('reason', 'Unknown')}"
            )

        debug_history.append(
            {
                "attempt_id": iteration,
                "hypothesis": attempted_hypothesis,
                "repair_plan": repair_plan,
                "status": status,
                "comparison": comparison,
                "semantic_result": semantic_result,
            }
        )

    return current_code, 0, iteration, debug_history


def wave_debugging_single_agent(
    benchmark: str,
    design: str,
    spec: str,
    code: str,
    result_code_path: str,
    func_log: str,
    vcd_path: str,
    trace_level: int,
    mymodel: str,
    max_iteration: int = 10,
    fixed_context: str = "",
    previous_debug_history: list[dict[str, Any]] | None = None,
    use_semantic_evidence: bool = True,
    use_wave_memory: bool = True,
    use_online_research: bool = True,
) -> tuple[str, int, int, list[dict[str, Any]]]:
    """Single-agent wave-debug ablation based on the wave tool 2.2 prompt style."""

    iteration = 0
    debug_history: list[dict[str, Any]] = []
    del use_semantic_evidence  # This ablation applies only to the two-agent path.
    del use_online_research  # Single-agent mode has no separate research stage.
    prior_history = list(previous_debug_history or []) if use_wave_memory else []

    current_code = code
    current_func_log = func_log
    current_vcd_path = _copy_waveform_attempt(vcd_path, "initial") or Path(vcd_path)
    current_wave_message = waveform_trace_tool(
        benchmark,
        design,
        current_code,
        current_func_log,
        current_vcd_path,
        trace_level,
    )

    while iteration < max_iteration:
        iteration += 1
        prompt = _build_single_agent_prompt(
            spec=spec,
            current_code=current_code,
            current_func_log=current_func_log,
            current_wave_message=current_wave_message,
            history=(prior_history + debug_history) if use_wave_memory else [],
            fixed_context=fixed_context,
        )
        print(prompt)
        answer = askLLM(prompt, mymodel)
        print("Single-agent wave debugging result:")
        print(answer)

        hypothesis, repair_plan, new_code = _extract_single_agent_repair(answer)
        baseline_code = current_code
        baseline_func_log = current_func_log
        baseline_wave_message = current_wave_message
        baseline_vcd_path = current_vcd_path

        syntax_success, func_success, syn_log, new_func_log = _eval_candidate(
            benchmark,
            design,
            result_code_path,
            new_code,
        )
        attempt_vcd_path = _copy_waveform_attempt(vcd_path, str(iteration))

        if syntax_success == 0:
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": hypothesis,
                    "repair_plan": repair_plan,
                    "status": "syntax_invalid",
                    "actual_result": syn_log,
                }
            )
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            continue

        if func_success == 1:
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": hypothesis,
                    "repair_plan": repair_plan,
                    "status": "accepted",
                    "actual_result": "Functional simulation passed.",
                }
            )
            return new_code, func_success, iteration, debug_history

        comparison = _compare_failure_progress(baseline_func_log, new_func_log)
        if comparison["mismatch_count_increased"] or comparison["first_mismatch_earlier"]:
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": hypothesis,
                    "repair_plan": repair_plan,
                    "status": "worse_rollback",
                    "comparison": comparison,
                    "actual_result": (
                        "Mismatch count increased or first mismatch was earlier; "
                        "rollback patch for the next single-agent repair."
                    ),
                }
            )
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            continue

        if comparison["failure_signature_unchanged"]:
            debug_history.append(
                {
                    "attempt_id": iteration,
                    "hypothesis": hypothesis,
                    "repair_plan": repair_plan,
                    "status": "rejected",
                    "comparison": comparison,
                    "actual_result": (
                        "Failure signature unchanged; avoid repeating the same "
                        "hypothesis or repair target."
                    ),
                }
            )
            current_code = baseline_code
            current_func_log = baseline_func_log
            current_wave_message = baseline_wave_message
            current_vcd_path = baseline_vcd_path
            continue

        current_code = new_code
        current_func_log = new_func_log
        if attempt_vcd_path is not None:
            current_vcd_path = attempt_vcd_path
        current_wave_message = waveform_trace_tool(
            benchmark,
            design,
            current_code,
            current_func_log,
            current_vcd_path,
            trace_level,
        )
        status = (
            "improved_keep_candidate"
            if comparison["mismatch_count_decreased"] or comparison["first_mismatch_delayed"]
            else "ambiguous_keep_candidate"
        )
        debug_history.append(
            {
                "attempt_id": iteration,
                "hypothesis": hypothesis,
                "repair_plan": repair_plan,
                "status": status,
                "comparison": comparison,
                "actual_result": "Syntax-valid repair kept for the next single-agent iteration.",
            }
        )

    return current_code, 0, iteration, debug_history

if __name__ == '__main__':
    design = 'kmap2'
    spec = f"""
    I would like you to implement a module named TopModule with the following
interface. All input and output ports are one bit unless otherwise
specified.

 - input  a
 - input  b
 - input  c
 - input  d
 - output out

The module should implement the circuit described by the Karnaugh map
below.

              a,b
   c,d  0,0 0,1 1,1 1,0
   0,0 | 1 | 1 | 0 | 1 |
   0,1 | 1 | 0 | 0 | 1 |
   1,1 | 0 | 1 | 1 | 1 |
   1,0 | 1 | 1 | 0 | 0 |
"""
    code = f"""
module TopModule (
    input wire a,
    input wire b,
    input wire c,
    input wire d,
    output wire out
);

    // Implementing the logic from the K-map
    assign out = (a & ~b & ~c & d) | (a & b & ~c) | (a & b & d) | (~a & ~b & c & d) | (~a & b & ~c); 

endmodule
"""

    result_code_path = 'gpt-4o-mini/0423_222257/kmap2.v'
    syntax_success, func_success, syn_log, func_log = evalTask.evalTaskVerilogeval(design, result_code_path, code)
    wave_path = os.path.join("temp", design, "wave.vcd")
    res_code, fun_success, iter, trajectory = wave_debugging('verilogEval',design,spec,code,result_code_path,func_log,wave_path,trace_level=2,mymodel='gpt-4o-mini',max_iteration= 10)
