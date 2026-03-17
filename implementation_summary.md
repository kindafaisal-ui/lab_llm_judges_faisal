# Implementation Summary

## What I Built
I implemented a multi-model LLM-as-judge evaluation pipeline using LangChain
to evaluate patient record summarisation quality for a hospital use case.
The pipeline generates summaries using two models (GPT-4o-mini and DeepSeek-R1),
runs a keyword-based rule check on each summary, then uses a fixed GPT-4o-mini
judge to score each summary across five clinical criteria: factual completeness,
safety urgency, clinical accuracy, hallucination absent, and conciseness of tone.
Results are saved to a JSON file for analysis.

## Key Findings
Both models scored identically on overall quality (4.4/5), but differed
significantly on individual criteria. DeepSeek-R1 achieved a perfect 5.0/5
on hallucination absent and clinical accuracy, while GPT-4o-mini scored higher
on factual completeness (5.0) and safety urgency (4.2). Safety urgency was
the weakest criterion for both models, meaning neither model consistently
flagged dangerous clinical findings with explicit urgency language.

## Recommendation
DeepSeek-R1 is recommended for hospital deployment because it never hallucinated
across all five test cases, supports fully self-hosted deployment for HIPAA
compliance, and achieves quality parity with GPT-4o-mini at comparable speed.
Total evaluation cost for both models across all 5 cases was $0.01737,
demonstrating the extremely low cost of this LLM-as-judge approach.
