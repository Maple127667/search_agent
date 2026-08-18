"""Strict conversion of model JSON into a synthesized answer with citations."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from search_agent.domain import AnswerDraft, Citation, Evidence

from .errors import AnswerFormatError

_MARKER = re.compile(r"\[(\d+)\]")


class AnswerParser:
    def parse(self, raw: str, evidence: tuple[Evidence, ...]) -> AnswerDraft:
        payload = self._load_json(raw)
        answer = payload.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise AnswerFormatError("answer must be a non-empty string")
        citations_value = payload.get("citations")
        if not isinstance(citations_value, list) or not citations_value:
            raise AnswerFormatError("citations must be a non-empty array")
        allowed = {item.evidence_id for item in evidence}
        citations: list[Citation] = []
        markers: list[int] = []
        for value in citations_value:
            if not isinstance(value, Mapping):
                raise AnswerFormatError("each citation must be an object")
            marker = value.get("marker")
            if not isinstance(marker, int) or isinstance(marker, bool) or marker < 1:
                raise AnswerFormatError("citation marker must be a positive integer")
            if marker in markers:
                raise AnswerFormatError("citation markers must be unique")
            evidence_id = value.get("evidence_id")
            if not isinstance(evidence_id, str) or evidence_id not in allowed:
                raise AnswerFormatError("citation references unknown evidence")
            quote = value.get("quote")
            if quote is not None and (not isinstance(quote, str) or not quote.strip()):
                raise AnswerFormatError("citation quote must be a non-empty string or null")
            markers.append(marker)
            citations.append(Citation(marker=marker, evidence_id=evidence_id, quote=quote))
        referenced = {int(value) for value in _MARKER.findall(answer)}
        defined = set(markers)
        missing = sorted(referenced - defined)
        if missing:
            raise AnswerFormatError(f"answer uses undefined citation markers: {missing}")
        unused = sorted(defined - referenced)
        if unused:
            raise AnswerFormatError(
                f"citations define markers not used in the answer: {unused}"
            )
        return AnswerDraft(text=answer.strip(), citations=tuple(citations))

    @staticmethod
    def _load_json(raw: str) -> Mapping[str, object]:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1])
                if text.lstrip().startswith("json"):
                    text = text.lstrip()[4:].lstrip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise AnswerFormatError("model output is not valid JSON") from error
        if not isinstance(payload, Mapping):
            raise AnswerFormatError("model output must be a JSON object")
        return payload

