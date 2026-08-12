"""Generate, validate, optionally repair, and safely release an answer."""

from __future__ import annotations

from search_agent.application.evidence import EvidenceReadiness
from search_agent.domain import GateDecision, GateStatus
from search_agent.ports import LanguageModelPort, ModelProtocolError, TokenUsage

from .commands import GenerateAnswer
from .errors import AnswerFormatError
from .gate import ClaimGate
from .parsing import AnswerParser
from .prompting import AnswerPromptBuilder
from .results import AnswerResult, AnswerStatus


class AnsweringService:
    def __init__(
        self,
        model: LanguageModelPort,
        prompts: AnswerPromptBuilder,
        parser: AnswerParser,
        gate: ClaimGate,
    ) -> None:
        self._model = model
        self._prompts = prompts
        self._parser = parser
        self._gate = gate

    async def generate(self, command: GenerateAnswer) -> AnswerResult:
        if command.prepared.readiness is EvidenceReadiness.INSUFFICIENT:
            decision = GateDecision(
                GateStatus.NEED_MORE_EVIDENCE,
                coverage=0.0,
                reasons=("prepared evidence did not satisfy coverage requirements",),
            )
            return AnswerResult(
                AnswerStatus.NEED_MORE_EVIDENCE,
                "Insufficient evidence to answer reliably.",
                decision,
            )

        issues: tuple[str, ...] = ()
        previous: str | None = None
        input_tokens = 0
        output_tokens = 0
        last_model_id: str | None = None
        last_decision = GateDecision(
            GateStatus.REFUSE, 0.0, ("no validated model response",)
        )
        total_attempts = self._gate.policy.max_repair_attempts + 1
        for attempt in range(1, total_attempts + 1):
            request = self._prompts.build(
                command.query,
                command.prepared.evidence,
                repair_issues=issues,
                previous_output=previous,
            )
            try:
                response = await self._model.complete(request)
                input_tokens += response.usage.input_tokens
                output_tokens += response.usage.output_tokens
                last_model_id = response.model_id
                previous = response.text
                draft = self._parser.parse(response.text, command.prepared.evidence)
                decision = self._gate.evaluate(draft, command.prepared.evidence)
                last_decision = decision
                if decision.status is GateStatus.PASS:
                    return AnswerResult(
                        AnswerStatus.ANSWERED,
                        draft.text,
                        decision,
                        draft=draft,
                        model_id=response.model_id,
                        usage=TokenUsage(input_tokens, output_tokens),
                        attempts=attempt,
                    )
                issues = decision.reasons
            except ModelProtocolError as error:
                issues = (str(error),)
                last_decision = GateDecision(GateStatus.REFUSE, 0.0, issues)
            except AnswerFormatError as error:
                issues = (str(error),)
                last_decision = GateDecision(GateStatus.REFUSE, 0.0, issues)
        return AnswerResult(
            AnswerStatus.REFUSED,
            "Available evidence could not support a validated answer.",
            last_decision,
            model_id=last_model_id,
            usage=TokenUsage(input_tokens, output_tokens),
            attempts=total_attempts,
        )

