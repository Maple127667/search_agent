"""Strict conversion of model JSON into domain claims and citations."""

from __future__ import annotations

import json
from collections.abc import Mapping

from search_agent.domain import AnswerDraft, Citation, Claim, Evidence, stable_id

from .errors import AnswerFormatError


class AnswerParser:
    def parse(self, raw: str, evidence: tuple[Evidence, ...]) -> AnswerDraft:
        payload = self._load_json(raw)
        claims_value = payload.get("claims")
        if not isinstance(claims_value, list) or not claims_value:
            raise AnswerFormatError("claims must be a non-empty array")
        allowed = {item.evidence_id for item in evidence}
        claims: list[Claim] = []
        for claim_index, value in enumerate(claims_value):
            if not isinstance(value, Mapping):
                raise AnswerFormatError("each claim must be an object")
            text = value.get("text")
            if not isinstance(text, str) or not text.strip():
                raise AnswerFormatError("claim text must be non-empty")
            citations_value = value.get("citations")
            if not isinstance(citations_value, list):
                raise AnswerFormatError("claim citations must be an array")
            citations: list[Citation] = []
            for citation_index, citation_value in enumerate(citations_value):
                if not isinstance(citation_value, Mapping):
                    raise AnswerFormatError("each citation must be an object")
                evidence_id = citation_value.get("evidence_id")
                if not isinstance(evidence_id, str) or evidence_id not in allowed:
                    raise AnswerFormatError("citation references unknown evidence")
                quote = citation_value.get("quote")
                if quote is not None and not isinstance(quote, str):
                    raise AnswerFormatError("citation quote must be a string or null")
                citations.append(
                    Citation(
                        citation_id=stable_id(
                            "citation",
                            str(claim_index),
                            str(citation_index),
                            evidence_id,
                        ),
                        evidence_id=evidence_id,
                        quote=quote,
                    )
                )
            claims.append(
                Claim(
                    claim_id=stable_id("claim", str(claim_index), text),
                    text=text,
                    citations=tuple(citations),
                )
            )
        rendered = self._render(tuple(claims), evidence)
        return AnswerDraft(rendered, tuple(claims))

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

    @staticmethod
    def _render(claims: tuple[Claim, ...], evidence: tuple[Evidence, ...]) -> str:
        numbers = {item.evidence_id: index for index, item in enumerate(evidence, start=1)}
        lines: list[str] = []
        for claim in claims:
            citations = sorted({numbers[item.evidence_id] for item in claim.citations})
            suffix = "" if not citations else " " + "".join(f"[{number}]" for number in citations)
            lines.append(f"{claim.text.strip()}{suffix}")
        return "\n\n".join(lines)

