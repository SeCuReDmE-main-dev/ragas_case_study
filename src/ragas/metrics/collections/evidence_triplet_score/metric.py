"""Evidence triplet score metric - Modern collections implementation."""

import typing as t

from ragas.metrics.collections.base import BaseMetric
from ragas.metrics.collections.factual_correctness.util import (
    ClaimDecompositionInput,
    ClaimDecompositionOutput,
    ClaimDecompositionPrompt,
)
from ragas.metrics.result import MetricResult

from .util import (
    ClaimEvidenceTripletInput,
    ClaimEvidenceTripletOutput,
    ClaimEvidenceTripletPrompt,
    EvidenceTripletInput,
    EvidenceTripletOutput,
    EvidenceTripletPrompt,
)

if t.TYPE_CHECKING:
    from ragas.llms.base import InstructorBaseRagasLLM


class EvidenceTripletScore(BaseMetric):
    """
    Evaluate RAG evidence as truth, indeterminacy, and falsity.

    This metric evaluates a generated response against retrieved contexts and
    returns a neutrosophic evidence triplet:
    - truth: evidence supports the response
    - indeterminacy: evidence is missing, incomplete, ambiguous, or insufficient
    - falsity: evidence contradicts the response or exposes unsupported claims

    The triplet dimensions are independent and should not be normalized to sum
    to 1.0. This preserves the neutrosophic interpretation introduced by
    Florentin Smarandache while keeping the metric opt-in and compatible with
    Ragas' collections API.

    Usage:
        >>> from openai import AsyncOpenAI
        >>> from ragas.llms.base import llm_factory
        >>> from ragas.metrics.collections import EvidenceTripletScore
        >>>
        >>> client = AsyncOpenAI()
        >>> llm = llm_factory("gpt-4o-mini", client=client)
        >>> metric = EvidenceTripletScore(llm=llm)
        >>> result = await metric.ascore(
        ...     user_input="What caused the outage?",
        ...     response="The outage was caused by a database failover.",
        ...     retrieved_contexts=[
        ...         "Network routing errors were detected during the outage.",
        ...         "Root cause analysis is still pending.",
        ...     ],
        ... )
        >>> print(result.value)

    Attributes:
        llm: Modern instructor-based LLM used for structured evidence scoring.
        name: Metric name.
    """

    llm: "InstructorBaseRagasLLM"

    def __init__(
        self,
        llm: "InstructorBaseRagasLLM",
        name: str = "evidence_triplet_score",
        analysis_mode: t.Literal["holistic", "claim_aware"] = "holistic",
        **kwargs,
    ):
        self.llm = llm
        self.analysis_mode = analysis_mode
        self.scoring_prompt = EvidenceTripletPrompt()
        self.claim_decomposition_prompt = ClaimDecompositionPrompt()
        self.claim_scoring_prompt = ClaimEvidenceTripletPrompt()
        if analysis_mode not in {"holistic", "claim_aware"}:
            raise ValueError("analysis_mode must be 'holistic' or 'claim_aware'.")
        super().__init__(name=name, **kwargs)

    async def ascore(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: t.List[str],
        reference: t.Optional[str] = None,
        reference_contexts: t.Optional[t.List[str]] = None,
    ) -> MetricResult:
        """
        Calculate a neutrosophic evidence triplet.

        Args:
            user_input: The question or input provided to the RAG system.
            response: The generated response to evaluate.
            retrieved_contexts: Context passages retrieved for the response.
            reference: Optional expected answer used as supplemental evidence.
            reference_contexts: Optional expected supporting contexts.

        Returns:
            MetricResult whose value is a dict with truth, indeterminacy, and
            falsity scores in [0.0, 1.0], and whose reason explains the scoring.
        """
        self._validate_inputs(
            user_input=user_input,
            response=response,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
            reference_contexts=reference_contexts,
        )

        if self.analysis_mode == "claim_aware":
            return await self._score_claim_aware(
                user_input=user_input,
                response=response,
                retrieved_contexts=retrieved_contexts,
                reference=reference,
                reference_contexts=reference_contexts,
            )

        return await self._score_holistic(
            user_input=user_input,
            response=response,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
            reference_contexts=reference_contexts,
        )

    async def _score_holistic(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: t.List[str],
        reference: t.Optional[str] = None,
        reference_contexts: t.Optional[t.List[str]] = None,
    ) -> MetricResult:
        """Score the full response in one holistic evaluation pass."""

        prompt_input = EvidenceTripletInput(
            user_input=user_input,
            response=response,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
            reference_contexts=reference_contexts,
        )
        prompt_str = self.scoring_prompt.to_string(prompt_input)
        result: EvidenceTripletOutput = await self.llm.agenerate(
            prompt_str, EvidenceTripletOutput
        )
        self._validate_output(result)

        return MetricResult(
            value={
                "truth": float(result.truth),
                "indeterminacy": float(result.indeterminacy),
                "falsity": float(result.falsity),
            },
            reason=result.reason,
            traces={
                "input": prompt_input.model_dump(),
                "output": {
                    "truth": float(result.truth),
                    "indeterminacy": float(result.indeterminacy),
                    "falsity": float(result.falsity),
                    "reason": result.reason,
                },
            },
        )

    async def _score_claim_aware(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: t.List[str],
        reference: t.Optional[str] = None,
        reference_contexts: t.Optional[t.List[str]] = None,
    ) -> MetricResult:
        """Score the response claim by claim, then aggregate the triplet."""
        claims = await self._decompose_response_into_claims(response)
        if not claims:
            holistic_result = await self._score_holistic(
                user_input=user_input,
                response=response,
                retrieved_contexts=retrieved_contexts,
                reference=reference,
                reference_contexts=reference_contexts,
            )
            assert holistic_result.traces is not None
            return MetricResult(
                value=holistic_result.value,
                reason=holistic_result.reason,
                traces={
                    "input": holistic_result.traces["input"],
                    "output": {
                        **holistic_result.traces["output"],
                        "analysis_mode": "claim_aware",
                        "fallback": "holistic_no_claims",
                        "claims": [],
                    },
                },
            )

        claim_outputs = []
        for claim in claims:
            claim_input = ClaimEvidenceTripletInput(
                user_input=user_input,
                claim=claim,
                retrieved_contexts=retrieved_contexts,
                reference=reference,
                reference_contexts=reference_contexts,
            )
            prompt_str = self.claim_scoring_prompt.to_string(claim_input)
            claim_result: ClaimEvidenceTripletOutput = await self.llm.agenerate(
                prompt_str, ClaimEvidenceTripletOutput
            )
            self._validate_output(claim_result)
            if claim_result.claim != claim:
                raise ValueError("claim-aware evidence output must preserve the claim.")
            claim_outputs.append(claim_result)

        aggregated = self._aggregate_claim_outputs(claim_outputs)
        return MetricResult(
            value=aggregated,
            reason=f"Claim-aware aggregation across {len(claim_outputs)} claims.",
            traces={
                "input": {
                    "user_input": user_input,
                    "response": response,
                    "retrieved_contexts": retrieved_contexts,
                    "reference": reference,
                    "reference_contexts": reference_contexts,
                },
                "output": {
                    **aggregated,
                    "reason": f"Claim-aware aggregation across {len(claim_outputs)} claims.",
                    "analysis_mode": "claim_aware",
                    "aggregation": "mean",
                    "claims": [
                        {
                            "claim": claim_output.claim,
                            "truth": float(claim_output.truth),
                            "indeterminacy": float(claim_output.indeterminacy),
                            "falsity": float(claim_output.falsity),
                            "reason": claim_output.reason,
                        }
                        for claim_output in claim_outputs
                    ],
                },
            },
        )

    async def _decompose_response_into_claims(self, response: str) -> t.List[str]:
        """Decompose the response into claims using existing Ragas patterns."""
        input_data = ClaimDecompositionInput(
            response=response,
            atomicity="high",
            coverage="high",
        )
        prompt_str = self.claim_decomposition_prompt.to_string(input_data)
        result: ClaimDecompositionOutput = await self.llm.agenerate(
            prompt_str, ClaimDecompositionOutput
        )
        return [claim.strip() for claim in result.claims if claim.strip()]

    def _aggregate_claim_outputs(
        self, claim_outputs: t.List[ClaimEvidenceTripletOutput]
    ) -> t.Dict[str, float]:
        """Aggregate claim-aware triplets back into one response-level triplet."""
        count = len(claim_outputs)
        return {
            "truth": round(sum(output.truth for output in claim_outputs) / count, 2),
            "indeterminacy": round(
                sum(output.indeterminacy for output in claim_outputs) / count, 2
            ),
            "falsity": round(
                sum(output.falsity for output in claim_outputs) / count, 2
            ),
        }

    def _validate_inputs(
        self,
        user_input: str,
        response: str,
        retrieved_contexts: t.List[str],
        reference: t.Optional[str] = None,
        reference_contexts: t.Optional[t.List[str]] = None,
    ) -> None:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input is missing. Please add user_input.")
        if not isinstance(response, str) or not response.strip():
            raise ValueError("response is missing. Please add response.")
        if not isinstance(retrieved_contexts, list) or not retrieved_contexts:
            raise ValueError(
                "retrieved_contexts is missing. Please add retrieved_contexts."
            )
        if not all(isinstance(context, str) for context in retrieved_contexts):
            raise ValueError("retrieved_contexts must be a list of strings.")
        if not any(context.strip() for context in retrieved_contexts):
            raise ValueError(
                "retrieved_contexts must contain at least one non-empty context."
            )
        if reference is not None and (
            not isinstance(reference, str) or not reference.strip()
        ):
            raise ValueError(
                "reference must be a non-empty string when it is provided."
            )
        if reference_contexts is not None:
            if not isinstance(reference_contexts, list):
                raise ValueError("reference_contexts must be a list of strings.")
            if not all(isinstance(context, str) for context in reference_contexts):
                raise ValueError("reference_contexts must be a list of strings.")
            if reference_contexts and not any(
                context.strip() for context in reference_contexts
            ):
                raise ValueError(
                    "reference_contexts must contain at least one non-empty context."
                )

    def _validate_output(
        self, output: t.Union[EvidenceTripletOutput, ClaimEvidenceTripletOutput]
    ) -> None:
        values = {
            "truth": output.truth,
            "indeterminacy": output.indeterminacy,
            "falsity": output.falsity,
        }
        for name, value in values.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0.0, 1.0], got {value!r}.")
        if not output.reason.strip():
            raise ValueError("reason is missing from evidence triplet output.")


class NeutrosophicEvidenceTriplet(EvidenceTripletScore):
    """
    Academic-name alias for EvidenceTripletScore.

    This alias preserves the neutrosophic origin of the T/I/F model while
    keeping `EvidenceTripletScore` available as a product-facing metric name.
    """

    def __init__(
        self,
        llm: "InstructorBaseRagasLLM",
        name: str = "neutrosophic_evidence_triplet",
        **kwargs,
    ):
        super().__init__(llm=llm, name=name, **kwargs)
