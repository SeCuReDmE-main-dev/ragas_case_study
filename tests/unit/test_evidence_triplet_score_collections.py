"""Tests for EvidenceTripletScore metric (collections implementation)."""

import typing as t
from unittest.mock import AsyncMock, MagicMock

import pytest

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import EvidenceTripletScore, NeutrosophicEvidenceTriplet
from ragas.metrics.collections.evidence_triplet_score.util import (
    ClaimEvidenceTripletOutput,
    EvidenceTripletOutput,
)
from ragas.metrics.collections.factual_correctness.util import ClaimDecompositionOutput


class MockInstructorLLM(InstructorBaseRagasLLM):
    """Mock implementation of InstructorBaseRagasLLM for testing."""

    def __init__(self):
        self._agenerate_mock = AsyncMock()
        self._generate_mock = MagicMock()

    @property
    def agenerate_mock(self) -> AsyncMock:
        return self._agenerate_mock

    def generate(self, prompt, response_model):
        return self._generate_mock(prompt, response_model)

    async def agenerate(self, prompt, response_model):
        return await self._agenerate_mock(prompt, response_model)


@pytest.fixture
def mock_llm():
    """Fixture providing a mock LLM."""
    return MockInstructorLLM()


def make_output(
    truth: float = 0.5,
    indeterminacy: float = 0.3,
    falsity: float = 0.2,
    reason: str = "Evidence state evaluated.",
) -> EvidenceTripletOutput:
    return EvidenceTripletOutput(
        truth=truth,
        indeterminacy=indeterminacy,
        falsity=falsity,
        reason=reason,
    )


class TestEvidenceTripletScoreCollections:
    """Test cases for EvidenceTripletScore metric from collections."""

    def test_init_default_name(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)
        assert metric.name == "evidence_triplet_score"

    def test_neutrosophic_alias_default_name(self, mock_llm):
        metric = NeutrosophicEvidenceTriplet(llm=mock_llm)
        assert metric.name == "neutrosophic_evidence_triplet"

    def test_invalid_analysis_mode_raises_value_error(self, mock_llm):
        invalid_mode = t.cast(t.Any, "invalid")
        with pytest.raises(
            ValueError, match="analysis_mode must be 'holistic' or 'claim_aware'"
        ):
            EvidenceTripletScore(llm=mock_llm, analysis_mode=invalid_mode)

    @pytest.mark.asyncio
    async def test_supported_response_has_high_truth(self, mock_llm):
        mock_llm.agenerate_mock.return_value = make_output(
            truth=0.95,
            indeterminacy=0.05,
            falsity=0.0,
            reason="The context directly supports the response.",
        )

        metric = EvidenceTripletScore(llm=mock_llm)
        result = await metric.ascore(
            user_input="Where was Einstein born?",
            response="Einstein was born in Ulm, Germany.",
            retrieved_contexts=["Albert Einstein was born in Ulm, Germany."],
        )

        assert result.value == {
            "truth": 0.95,
            "indeterminacy": 0.05,
            "falsity": 0.0,
        }
        assert result.reason is not None
        assert "supports" in result.reason
        assert result.traces is not None
        assert set(result.traces) == {"input", "output"}
        assert result.traces["input"]["reference"] is None
        assert result.traces["input"]["reference_contexts"] is None

    @pytest.mark.asyncio
    async def test_insufficient_context_has_high_indeterminacy(self, mock_llm):
        mock_llm.agenerate_mock.return_value = make_output(
            truth=0.2,
            indeterminacy=0.85,
            falsity=0.1,
            reason="The retrieved context is insufficient to verify the answer.",
        )

        metric = EvidenceTripletScore(llm=mock_llm)
        result = await metric.ascore(
            user_input="What caused the outage?",
            response="The outage was caused by a database failover.",
            retrieved_contexts=["Root cause analysis is still pending."],
        )

        assert result.value["indeterminacy"] == 0.85
        assert result.value["truth"] == 0.2
        assert result.reason is not None
        assert "insufficient" in result.reason

    @pytest.mark.asyncio
    async def test_contradictory_context_has_high_falsity(self, mock_llm):
        mock_llm.agenerate_mock.return_value = make_output(
            truth=0.1,
            indeterminacy=0.25,
            falsity=0.9,
            reason="The retrieved context contradicts the response.",
        )

        metric = EvidenceTripletScore(llm=mock_llm)
        result = await metric.ascore(
            user_input="What caused the outage?",
            response="The outage was caused by a database failover.",
            retrieved_contexts=[
                "The database failover completed successfully.",
                "The outage was caused by network routing errors.",
            ],
        )

        assert result.value["falsity"] == 0.9
        assert result.value["truth"] == 0.1
        assert result.reason is not None
        assert "contradicts" in result.reason

    @pytest.mark.asyncio
    async def test_mixed_evidence_preserves_independent_scores(self, mock_llm):
        mock_llm.agenerate_mock.return_value = make_output(
            truth=0.7,
            indeterminacy=0.6,
            falsity=0.4,
            reason="Some claims are supported, while other claims remain unclear.",
        )

        metric = EvidenceTripletScore(llm=mock_llm)
        result = await metric.ascore(
            user_input="Summarize the incident.",
            response="The incident involved network errors and a database failover.",
            retrieved_contexts=[
                "Network routing errors were detected.",
                "Database status is not yet confirmed.",
            ],
        )

        assert result.value == {
            "truth": 0.7,
            "indeterminacy": 0.6,
            "falsity": 0.4,
        }

    @pytest.mark.asyncio
    async def test_claim_aware_mode_aggregates_per_claim_results(self, mock_llm):
        mock_llm.agenerate_mock.side_effect = [
            ClaimDecompositionOutput(
                claims=[
                    "The outage involved network routing errors.",
                    "The outage was caused by a database failover.",
                ]
            ),
            ClaimEvidenceTripletOutput(
                claim="The outage involved network routing errors.",
                truth=0.9,
                indeterminacy=0.1,
                falsity=0.0,
                reason="Retrieved context directly supports the network claim.",
            ),
            ClaimEvidenceTripletOutput(
                claim="The outage was caused by a database failover.",
                truth=0.1,
                indeterminacy=0.7,
                falsity=0.8,
                reason="Available evidence is unresolved and partly contradictory.",
            ),
        ]

        metric = EvidenceTripletScore(llm=mock_llm, analysis_mode="claim_aware")
        result = await metric.ascore(
            user_input="What caused the outage?",
            response="The outage involved network routing errors and a database failover.",
            retrieved_contexts=[
                "Network routing errors were detected during the outage window.",
                "Root cause analysis is still pending.",
            ],
            reference="The root cause remains under investigation.",
        )

        assert result.value == {
            "truth": 0.5,
            "indeterminacy": 0.4,
            "falsity": 0.4,
        }
        assert result.reason == "Claim-aware aggregation across 2 claims."
        assert result.traces is not None
        assert result.traces["output"]["analysis_mode"] == "claim_aware"
        assert result.traces["output"]["aggregation"] == "mean"
        assert len(result.traces["output"]["claims"]) == 2
        assert (
            result.traces["output"]["claims"][1]["claim"]
            == "The outage was caused by a database failover."
        )

    @pytest.mark.asyncio
    async def test_claim_aware_mode_uses_optional_reference_inputs(self, mock_llm):
        mock_llm.agenerate_mock.side_effect = [
            ClaimDecompositionOutput(claims=["Hamlet was written by Shakespeare."]),
            ClaimEvidenceTripletOutput(
                claim="Hamlet was written by Shakespeare.",
                truth=0.95,
                indeterminacy=0.05,
                falsity=0.0,
                reason="Retrieved context and reference support the claim.",
            ),
        ]

        metric = EvidenceTripletScore(llm=mock_llm, analysis_mode="claim_aware")
        result = await metric.ascore(
            user_input="Who wrote Hamlet?",
            response="Hamlet was written by Shakespeare.",
            retrieved_contexts=["Hamlet is a tragedy written by William Shakespeare."],
            reference="William Shakespeare wrote Hamlet.",
            reference_contexts=["Shakespeare authored Hamlet."],
        )

        prompt_str, response_model = mock_llm.agenerate_mock.await_args_list[1].args

        assert response_model is ClaimEvidenceTripletOutput
        assert "William Shakespeare wrote Hamlet." in prompt_str
        assert "Shakespeare authored Hamlet." in prompt_str
        assert result.traces is not None
        assert result.traces["output"]["analysis_mode"] == "claim_aware"
        assert result.value["truth"] == 0.95

    @pytest.mark.asyncio
    async def test_claim_aware_mode_falls_back_to_holistic_when_no_claims(
        self, mock_llm
    ):
        mock_llm.agenerate_mock.side_effect = [
            ClaimDecompositionOutput(claims=[]),
            make_output(
                truth=0.3,
                indeterminacy=0.6,
                falsity=0.4,
                reason="Holistic fallback judged the unresolved evidence state.",
            ),
        ]

        metric = EvidenceTripletScore(llm=mock_llm, analysis_mode="claim_aware")
        result = await metric.ascore(
            user_input="What caused the outage?",
            response="The outage was caused by a database failover.",
            retrieved_contexts=["Root cause analysis is still pending."],
        )

        assert result.value == {
            "truth": 0.3,
            "indeterminacy": 0.6,
            "falsity": 0.4,
        }
        assert result.traces is not None
        assert result.traces["output"]["analysis_mode"] == "claim_aware"
        assert result.traces["output"]["fallback"] == "holistic_no_claims"
        assert result.traces["output"]["claims"] == []

    @pytest.mark.asyncio
    async def test_optional_reference_inputs_are_passed_to_prompt(self, mock_llm):
        mock_llm.agenerate_mock.return_value = make_output(
            truth=0.8,
            indeterminacy=0.2,
            falsity=0.1,
            reason="Retrieved context supports the answer and reference reinforces it.",
        )

        metric = EvidenceTripletScore(llm=mock_llm)
        result = await metric.ascore(
            user_input="Who wrote Hamlet?",
            response="Hamlet was written by Shakespeare.",
            retrieved_contexts=["Hamlet is a tragedy written by William Shakespeare."],
            reference="William Shakespeare wrote Hamlet.",
            reference_contexts=["Shakespeare authored Hamlet."],
        )

        prompt_str, response_model = mock_llm.agenerate_mock.await_args.args

        assert response_model is EvidenceTripletOutput
        assert "William Shakespeare wrote Hamlet." in prompt_str
        assert "Shakespeare authored Hamlet." in prompt_str
        assert result.traces is not None
        assert (
            result.traces["input"]["reference"] == "William Shakespeare wrote Hamlet."
        )
        assert result.traces["input"]["reference_contexts"] == [
            "Shakespeare authored Hamlet."
        ]
        assert result.traces["output"] == {
            "truth": 0.8,
            "indeterminacy": 0.2,
            "falsity": 0.1,
            "reason": "Retrieved context supports the answer and reference reinforces it.",
        }

    @pytest.mark.asyncio
    async def test_abatch_score_preserves_order_and_trace_shape(self, mock_llm):
        mock_llm.agenerate_mock.side_effect = [
            make_output(
                truth=0.9,
                indeterminacy=0.1,
                falsity=0.0,
                reason="Fully supported.",
            ),
            make_output(
                truth=0.25,
                indeterminacy=0.7,
                falsity=0.35,
                reason="Evidence remains incomplete.",
            ),
        ]

        metric = EvidenceTripletScore(llm=mock_llm)
        results = await metric.abatch_score(
            [
                {
                    "user_input": "Where was Einstein born?",
                    "response": "Einstein was born in Ulm, Germany.",
                    "retrieved_contexts": [
                        "Albert Einstein was born in Ulm, Germany on March 14, 1879."
                    ],
                },
                {
                    "user_input": "What caused the outage?",
                    "response": "The outage was caused by a database failover.",
                    "retrieved_contexts": ["Root cause analysis is still pending."],
                    "reference": "The root cause is still under investigation.",
                    "reference_contexts": [
                        "The incident review did not confirm the final cause."
                    ],
                },
            ]
        )

        assert len(results) == 2
        assert results[0].value["truth"] == 0.9
        assert results[1].value["indeterminacy"] == 0.7
        assert results[0].traces is not None
        assert results[1].traces is not None
        assert set(results[0].traces) == {"input", "output"}
        assert set(results[1].traces) == {"input", "output"}
        assert results[1].traces["input"]["reference"] == (
            "The root cause is still under investigation."
        )
        assert mock_llm.agenerate_mock.await_count == 2

    @pytest.mark.asyncio
    async def test_missing_user_input_raises_value_error(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(ValueError, match="user_input is missing"):
            await metric.ascore(
                user_input="",
                response="A response.",
                retrieved_contexts=["Context."],
            )

    @pytest.mark.asyncio
    async def test_missing_response_raises_value_error(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(ValueError, match="response is missing"):
            await metric.ascore(
                user_input="Question?",
                response="",
                retrieved_contexts=["Context."],
            )

    @pytest.mark.asyncio
    async def test_missing_contexts_raises_value_error(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(ValueError, match="retrieved_contexts is missing"):
            await metric.ascore(
                user_input="Question?",
                response="A response.",
                retrieved_contexts=[],
            )

    @pytest.mark.asyncio
    async def test_empty_contexts_raises_value_error(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(ValueError, match="non-empty context"):
            await metric.ascore(
                user_input="Question?",
                response="A response.",
                retrieved_contexts=["  "],
            )

    @pytest.mark.asyncio
    async def test_invalid_output_reason_raises_value_error(self, mock_llm):
        mock_llm.agenerate_mock.return_value = make_output(
            truth=0.4,
            indeterminacy=0.5,
            falsity=0.6,
            reason=" ",
        )

        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(ValueError, match="reason is missing"):
            await metric.ascore(
                user_input="Question?",
                response="A response.",
                retrieved_contexts=["Context."],
            )

    @pytest.mark.asyncio
    async def test_blank_reference_raises_value_error(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(ValueError, match="reference must be a non-empty string"):
            await metric.ascore(
                user_input="Question?",
                response="A response.",
                retrieved_contexts=["Context."],
                reference=" ",
            )

    @pytest.mark.asyncio
    async def test_blank_reference_contexts_raise_value_error(self, mock_llm):
        metric = EvidenceTripletScore(llm=mock_llm)

        with pytest.raises(
            ValueError,
            match="reference_contexts must contain at least one non-empty context",
        ):
            await metric.ascore(
                user_input="Question?",
                response="A response.",
                retrieved_contexts=["Context."],
                reference_contexts=["  "],
            )
