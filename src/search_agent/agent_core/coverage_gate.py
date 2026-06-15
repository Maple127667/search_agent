from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class FocusQuality:
    sufficient: bool
    reason: str
    focus_terms: list[str] = field(default_factory=list)
    covered_focus_terms: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CoverageSignals:
    has_ranked_hits: bool
    requested_limit: int
    selected_sources: list[str]
    available_sources: list[str]
    high_value_sources: list[str]
    concrete_sources: list[str]
    concrete_required: bool
    needs_cross_file_coverage: bool
    comparison_required: bool
    evidence_goal: str = ""
    stop_when: str = ""
    stop_condition_met: bool = True
    focus_quality: FocusQuality = field(default_factory=lambda: FocusQuality(True, "no_focus_terms"))


def desired_coverage_source_count(available_sources: list[str]) -> int:
    count = len(available_sources)
    if count <= 12:
        return count
    return min(24, max(12, int(count * 0.75)))


def decide_coverage(signals: CoverageSignals) -> dict[str, object]:
    selected_sources = _dedupe(signals.selected_sources, limit=80)
    available_sources = _dedupe(signals.available_sources, limit=80)
    high_value_sources = _dedupe(signals.high_value_sources, limit=80)
    concrete_sources = _dedupe(signals.concrete_sources, limit=80)
    focus_quality = signals.focus_quality

    if not signals.has_ranked_hits:
        if signals.concrete_required and (available_sources or high_value_sources):
            missing_sources = high_value_sources or available_sources
            return _base_result(
                signals,
                selected_sources=selected_sources,
                available_sources=available_sources,
                concrete_sources=concrete_sources,
                sufficient=False,
                should_continue=False,
                reason="missing_concrete_value",
                stopped_reason="supplement_request_repeated",
                missing_sources=missing_sources[:30],
                supplement_limit=min(24, max(signals.requested_limit, len(missing_sources) * 2, 8)),
                concrete_value_required=True,
                concrete_value_sources=[],
                stop_policy="候选证据被相关度门控过滤后仍未找到具体值；回答阶段必须说明缺少可引用的具体值证据。",
            )
        return _base_result(
            signals,
            selected_sources=[],
            available_sources=available_sources,
            concrete_sources=concrete_sources,
            sufficient=False,
            should_continue=False,
            reason="no_evidence",
            missing_sources=available_sources[:20],
            stop_policy="没有候选证据可补读，回答阶段必须说明证据不足。",
        )

    if not signals.needs_cross_file_coverage and signals.stop_when and not signals.stop_condition_met:
        return _base_result(
            signals,
            selected_sources=selected_sources,
            available_sources=available_sources,
            concrete_sources=concrete_sources,
            sufficient=False,
            should_continue=True,
            reason="stop_condition_not_met",
            missing_sources=available_sources[:30],
            supplement_limit=max(signals.requested_limit, 8),
            focus_terms=focus_quality.focus_terms,
            covered_focus_terms=focus_quality.covered_focus_terms,
            stop_policy="Agent-provided stop_when is not covered by evidence yet; continue tool calls.",
        )

    missing_high_value_sources = [source for source in high_value_sources if source not in set(selected_sources)]
    missing_concrete_sources = [source for source in high_value_sources if source not in set(concrete_sources)]
    if signals.concrete_required and not concrete_sources:
        return _base_result(
            signals,
            selected_sources=selected_sources,
            available_sources=available_sources,
            concrete_sources=[],
            sufficient=False,
            should_continue=bool(missing_concrete_sources),
            reason="missing_concrete_value",
            missing_sources=missing_concrete_sources[:30],
            supplement_limit=min(24, max(signals.requested_limit, len(missing_concrete_sources) * 2, 8)),
            focus_terms=focus_quality.focus_terms,
            covered_focus_terms=focus_quality.covered_focus_terms,
            concrete_value_required=True,
            concrete_value_sources=[],
            stop_policy="Concrete-value questions require evidence containing an actual value, not only matching filenames, headings, or rough summaries.",
        )

    if not focus_quality.sufficient and missing_high_value_sources:
        return _base_result(
            signals,
            selected_sources=selected_sources,
            available_sources=available_sources,
            concrete_sources=concrete_sources,
            sufficient=False,
            should_continue=True,
            reason=focus_quality.reason,
            missing_sources=missing_high_value_sources[:30],
            supplement_limit=min(24, max(signals.requested_limit, len(missing_high_value_sources) * 2, 8)),
            focus_terms=focus_quality.focus_terms,
            covered_focus_terms=focus_quality.covered_focus_terms,
            stop_policy="直接问答也必须覆盖问题焦点；已有证据只含弱关键词时继续补读候选文件。",
        )

    if signals.needs_cross_file_coverage:
        desired_sources = desired_coverage_source_count(available_sources)
        missing_sources = [source for source in available_sources if source not in set(selected_sources)]
        sufficient = len(selected_sources) >= min(desired_sources, len(available_sources))
        return _base_result(
            signals,
            selected_sources=selected_sources,
            available_sources=available_sources,
            concrete_sources=concrete_sources,
            sufficient=sufficient,
            should_continue=not sufficient and bool(missing_sources),
            reason="cross_file_source_coverage",
            missing_sources=missing_sources[:30],
            supplement_limit=min(24, max(signals.requested_limit, len(missing_sources) * 2, 8)),
            desired_source_count=desired_sources,
            needs_cross_file_coverage=True,
            stop_policy="综合/多文件问题必须优先覆盖候选 source，而不是凑满固定证据数。",
        )

    if signals.comparison_required:
        sufficient = len(selected_sources) >= min(2, len(available_sources) or 2)
        return _base_result(
            signals,
            selected_sources=selected_sources,
            available_sources=available_sources,
            concrete_sources=concrete_sources,
            sufficient=sufficient,
            should_continue=not sufficient and len(available_sources) > len(selected_sources),
            reason="comparison_requires_multiple_sides",
            missing_sources=[source for source in available_sources if source not in set(selected_sources)][:30],
            supplement_limit=max(signals.requested_limit, 8),
        )

    return _base_result(
        signals,
        selected_sources=selected_sources,
        available_sources=available_sources,
        concrete_sources=concrete_sources,
        sufficient=True,
        should_continue=False,
        reason="direct_answer_has_ranked_evidence",
        missing_sources=[],
        focus_terms=focus_quality.focus_terms,
        covered_focus_terms=focus_quality.covered_focus_terms,
        stop_policy="简单问题只需要足够直接的证据，不按固定数量凑证据。",
    )


def _base_result(
    signals: CoverageSignals,
    *,
    selected_sources: list[str],
    available_sources: list[str],
    concrete_sources: list[str],
    sufficient: bool,
    should_continue: bool,
    reason: str,
    missing_sources: list[str],
    supplement_limit: int | None = None,
    focus_terms: list[str] | None = None,
    covered_focus_terms: list[str] | None = None,
    concrete_value_required: bool | None = None,
    concrete_value_sources: list[str] | None = None,
    desired_source_count: int | None = None,
    needs_cross_file_coverage: bool | None = None,
    stopped_reason: str | None = None,
    stop_policy: str | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "sufficient": sufficient,
        "should_continue": should_continue,
        "reason": reason,
        "evidence_goal": signals.evidence_goal,
        "stop_when": signals.stop_when,
        "needs_cross_file_coverage": signals.needs_cross_file_coverage if needs_cross_file_coverage is None else needs_cross_file_coverage,
        "available_source_count": len(available_sources),
        "selected_source_count": len(selected_sources),
        "selected_sources": selected_sources[:30],
        "missing_sources": missing_sources,
        "concrete_value_required": signals.concrete_required if concrete_value_required is None else concrete_value_required,
        "concrete_value_sources": (concrete_sources if concrete_value_sources is None else concrete_value_sources)[:30],
    }
    if supplement_limit is not None:
        result["supplement_limit"] = supplement_limit
    if focus_terms is not None:
        result["focus_terms"] = focus_terms
    if covered_focus_terms is not None:
        result["covered_focus_terms"] = covered_focus_terms
    if desired_source_count is not None:
        result["desired_source_count"] = desired_source_count
    if stopped_reason:
        result["stopped_reason"] = stopped_reason
    if stop_policy:
        result["stop_policy"] = stop_policy
    return result


def _dedupe(values: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]
