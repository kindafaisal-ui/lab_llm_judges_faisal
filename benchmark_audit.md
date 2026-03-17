# Benchmark Audit

## Client Scenario
A mid-sized regional hospital wants to use an LLM to automatically summarize
patient electronic health records for attending physicians before consultations.
Key requirements: medical accuracy, completeness, appropriate clinical terminology,
HIPAA-conscious language. Main concerns: hallucination of medical facts, omission
of critical information such as allergies and medications.

---

## Benchmark 1: PDSQI-9 (Provider Documentation Summarisation Quality Instrument)
Year: 2025
Source: Croxford et al., JAMIA Vol.32 No.6, June 2025

Why it seemed relevant:
PDSQI-9 was built specifically to evaluate LLM-generated summaries of real EHR
data - exactly our use case. It was developed using a semi-Delphi consensus
process with physician raters and tested on GPT-4o, Mixtral, and Llama 3.

Contamination risk: LOW
The test set uses real de-identified EHR data from the University of Wisconsin
hospital system collected in 2023-2024. This is proprietary hospital data.

Saturation risk: LOW
Even top models score far below ceiling. The benchmark discriminates between
high- and low-quality summaries with strong statistical validity.

Format: Free-form text - LLM generates multi-document patient summary,
physicians score it on a 9-dimension rubric.

Verdict: USE/ADAPT - Adopt its 9 scoring criteria directly in our judge prompt.

---

## Benchmark 2: EHR Medical Summarisation Pilot (Diagnostics 2026)
Year: December 2025
Source: Diagnostics journal Vol.16, https://doi.org/10.3390/diagnostics16010003

Why it seemed relevant:
This study evaluates LLM summarisation of real EHR data using both automated
metrics AND LLM-as-judge. It evaluates exactly our task and tested six
open-source LLMs using criteria including relevance, completeness, redundancy,
coherence, terminology, and hallucinations.

Contamination risk: LOW
Uses proprietary Russian hospital EHR data from 2025, never publicly released.

Saturation risk: LOW
Results show moderate and inconsistent model performance across models.

Format: Free-form text summarisation, scored by LLM-as-judge on 6 criteria.

Verdict: ADAPT - Borrow the six evaluation criteria and LLM-as-judge approach.

---

## Benchmark 3: BioASQ 2025 MultiClinSum (13th Edition)
Year: 2025
Source: BioASQ Challenge, CLEF 2025, https://bioasq.org

Why it seemed relevant:
BioASQ is an annually updated biomedical NLP challenge. Its 2025 edition
introduced MultiClinSum - a multilingual clinical summarisation task - making
it directly relevant to our hospital scenario.

Contamination risk: LOW-MEDIUM
BioASQ uses new clinical data each year. The 2025 edition data would not have
been in training sets, though older editions may have influenced training.

Saturation risk: LOW
Clinical summarisation tasks remain challenging - no model achieves near-perfect
scores, especially on the multilingual dimension.

Format: Free-form abstractive summarisation (multi-document to summary).

Verdict: ADAPT - Use as a signal of general medical language capability,
supplement with PDSQI-9 style evaluation for production quality.
