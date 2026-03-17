# Lab: LLM as Judges
## Student: Faisal

## Chosen Scenario
Option B: Healthcare - A hospital wants to summarize patient records for
attending physicians before consultations. Requirements: preserve critical
medical information, accurate clinical terminology, flag safety-critical findings.
Key concerns: hallucination of medical facts, omission of critical information,
failure to flag urgent clinical issues.

## Approach
- Audited 3 modern benchmarks (PDSQI-9, EHR Diagnostics 2026, BioASQ 2025)
- Designed 5 custom evaluation prompts targeting different clinical failure modes
- Built LLM-as-judge pipeline using LangChain with 5 custom criteria
- Compared GPT-4o-mini vs DeepSeek-R1 using a fixed neutral judge

## How to Run
1. Install dependencies: pip install langchain langchain-openai python-dotenv
2. Create .env file with OPENAI_API_KEY and DEEPSEEK_API_KEY
3. Run: python3 llm_judge_evaluation.py
4. Results saved to evaluation_results_multimodel.json

## Key Result
Both models scored 4.4/5. DeepSeek-R1 recommended for deployment due to
perfect hallucination score (5.0/5) and HIPAA-compliant self-hosting capability.
