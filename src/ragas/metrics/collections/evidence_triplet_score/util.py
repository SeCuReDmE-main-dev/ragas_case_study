"""Evidence triplet score prompt classes and models."""

import typing as t

from pydantic import BaseModel, Field

from ragas.prompt.metrics.base_prompt import BasePrompt


class EvidenceTripletInput(BaseModel):
    """Input model for evidence triplet scoring."""

    user_input: str = Field(..., description="The user question or task")
    response: str = Field(..., description="The generated response to evaluate")
    retrieved_contexts: t.List[str] = Field(
        ..., description="Retrieved context passages used as evidence"
    )
    reference: t.Optional[str] = Field(
        default=None,
        description="Optional expected answer used as supplemental evidence",
    )
    reference_contexts: t.Optional[t.List[str]] = Field(
        default=None,
        description=(
            "Optional expected supporting contexts used as supplemental evidence"
        ),
    )


class EvidenceTripletOutput(BaseModel):
    """Structured output for evidence triplet scoring."""

    truth: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Degree to which retrieved evidence supports the response",
    )
    indeterminacy: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Degree to which retrieved evidence is missing, ambiguous, incomplete, "
            "or insufficient"
        ),
    )
    falsity: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Degree to which retrieved evidence contradicts the response or "
            "exposes unsupported claims"
        ),
    )
    reason: str = Field(..., description="Short explanation of the evidence state")


class ClaimEvidenceTripletInput(BaseModel):
    """Input model for claim-aware evidence triplet scoring."""

    user_input: str = Field(..., description="The user question or task")
    claim: str = Field(..., description="A single decomposed claim from the response")
    retrieved_contexts: t.List[str] = Field(
        ..., description="Retrieved context passages used as evidence"
    )
    reference: t.Optional[str] = Field(
        default=None,
        description="Optional expected answer used as supplemental evidence",
    )
    reference_contexts: t.Optional[t.List[str]] = Field(
        default=None,
        description=(
            "Optional expected supporting contexts used as supplemental evidence"
        ),
    )


class ClaimEvidenceTripletOutput(EvidenceTripletOutput):
    """Structured output for claim-aware evidence triplet scoring."""

    claim: str = Field(..., description="The original claim being evaluated")


class EvidenceTripletPrompt(BasePrompt[EvidenceTripletInput, EvidenceTripletOutput]):
    """Prompt for scoring RAG evidence as truth, indeterminacy, and falsity."""

    input_model = EvidenceTripletInput
    output_model = EvidenceTripletOutput

    instruction = """You are evaluating a generated RAG response against retrieved contexts.
Return a neutrosophic evidence triplet with three independent scores in [0.0, 1.0].

Definitions:
- truth: retrieved contexts or optional reference evidence support the generated response.
- indeterminacy: available evidence is missing, incomplete, ambiguous, pending, stale, or insufficient for judging the response.
- falsity: retrieved contexts or optional reference evidence contradict the response or show that important response claims are unsupported.

Important:
- The three scores are independent. Do not force them to sum to 1.
- Retrieved contexts are the primary evidence source.
- Use optional reference and reference_contexts only as supplemental evidence when they are provided.
- Use high indeterminacy when the available evidence does not provide enough support for judgment.
- Use high falsity when the evidence contradicts the response.
- Use high truth only when the response is supported by the evidence.
Return JSON with truth, indeterminacy, falsity, and reason."""

    examples = [
        (
            EvidenceTripletInput(
                user_input="Where was Albert Einstein born?",
                response="Albert Einstein was born in Ulm, Germany.",
                retrieved_contexts=[
                    "Albert Einstein was born in Ulm, Germany on March 14, 1879."
                ],
                reference="Albert Einstein was born in Ulm, Germany.",
            ),
            EvidenceTripletOutput(
                truth=0.95,
                indeterminacy=0.05,
                falsity=0.0,
                reason="The context directly supports the birthplace claim.",
            ),
        ),
        (
            EvidenceTripletInput(
                user_input="What caused the outage?",
                response="The outage was caused by a database failover.",
                retrieved_contexts=[
                    "Network routing errors were detected during the outage window.",
                    "Root cause analysis is still pending.",
                ],
                reference="The root cause remains under investigation.",
            ),
            EvidenceTripletOutput(
                truth=0.15,
                indeterminacy=0.65,
                falsity=0.55,
                reason=(
                    "The contexts do not confirm the database cause and provide "
                    "some contrary network evidence while root cause remains pending."
                ),
            ),
        ),
    ]


class ClaimEvidenceTripletPrompt(
    BasePrompt[ClaimEvidenceTripletInput, ClaimEvidenceTripletOutput]
):
    """Prompt for scoring one decomposed claim at a time."""

    input_model = ClaimEvidenceTripletInput
    output_model = ClaimEvidenceTripletOutput

    instruction = """You are evaluating one decomposed claim from a generated RAG response.
Return a neutrosophic evidence triplet with three independent scores in [0.0, 1.0].

Definitions:
- truth: retrieved contexts or optional reference evidence support the claim.
- indeterminacy: available evidence is missing, incomplete, ambiguous, pending, stale, or insufficient for judging the claim.
- falsity: retrieved contexts or optional reference evidence contradict the claim or show that the claim is unsupported.

Important:
- The three scores are independent. Do not force them to sum to 1.
- Retrieved contexts are the primary evidence source.
- Use optional reference and reference_contexts only as supplemental evidence when they are provided.
- Preserve the original claim text exactly in the `claim` field of the JSON output.
- Return JSON with claim, truth, indeterminacy, falsity, and reason."""

    examples = [
        (
            ClaimEvidenceTripletInput(
                user_input="Where was Albert Einstein born?",
                claim="Albert Einstein was born in Ulm, Germany.",
                retrieved_contexts=[
                    "Albert Einstein was born in Ulm, Germany on March 14, 1879."
                ],
                reference="Albert Einstein was born in Ulm, Germany.",
            ),
            ClaimEvidenceTripletOutput(
                claim="Albert Einstein was born in Ulm, Germany.",
                truth=0.95,
                indeterminacy=0.05,
                falsity=0.0,
                reason="The context directly supports the claim.",
            ),
        ),
        (
            ClaimEvidenceTripletInput(
                user_input="What caused the outage?",
                claim="The outage was caused by a database failover.",
                retrieved_contexts=[
                    "Network routing errors were detected during the outage window.",
                    "Root cause analysis is still pending.",
                ],
                reference="The root cause remains under investigation.",
            ),
            ClaimEvidenceTripletOutput(
                claim="The outage was caused by a database failover.",
                truth=0.15,
                indeterminacy=0.65,
                falsity=0.55,
                reason=(
                    "The available evidence does not confirm the database cause and "
                    "includes both uncertainty and contrary signals."
                ),
            ),
        ),
    ]
