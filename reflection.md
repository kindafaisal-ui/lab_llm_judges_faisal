# Reflection Questions

## Question 1: What would change if the client data was in French?

Almost everything in our evaluation design would need to be rebuilt from scratch,
even though the evaluation framework would stay the same. The benchmarks we
selected - PDSQI-9, the EHR Diagnostics 2026 pilot, and BioASQ MultiClinSum -
are all built on English clinical data from American and British hospital systems.
French medical documentation follows different conventions: drug names differ
(paracetamol instead of acetaminophen), clinical abbreviations differ, and French
hospital documentation structure follows different standards than American SOAP notes.

Our three models also perform differently in French. GPT-4o-mini handles French
reasonably well, but DeepSeek-R1 shows measurable performance drops in French
clinical language since it was predominantly trained on English data. Research on
MedExpQA showed that LLM performance on medical QA drops by around 10 accuracy
points for French compared to English, which directly supports why we cannot
assume our English evaluation results transfer to a French deployment.

For validation we would need French-speaking physicians as raters. The PDSQI-9
rubric would need translation and re-validation for French clinical context -
inter-rater reliability established in English does not automatically transfer.
This is not a simple translation problem, it is a full re-validation exercise
that would add months to the project timeline.

## Question 2: How do you respond to "is this model AGI-level?"

You respond honestly and directly: the question cannot be answered as stated,
because AGI-level has no agreed clinical or regulatory definition. What the
hospital is really asking underneath that question is either "can we trust this
model to work without physician supervision?" or "is this model as good as a
doctor?" Both have clear answers from our evaluation, and neither answer is yes.

Our best-performing model, DeepSeek-R1, scored 4.4 out of 5 on our rubric.
That sounds impressive until you look at what the failures were. Safety urgency
scored only 3.4/5 - both models consistently failed to flag dangerous clinical
findings with sufficient urgency. This is not an exotic edge case - it is a
routine situation in any busy hospital.

The honest professional answer is: under the conditions of this evaluation, for
this specific summarisation task, the model performs comparably to a careful
junior medical scribe. It is a useful tool for reducing physician documentation
burden under human oversight. It is not a replacement for clinical judgment.

## Question 3: What is the one thing you could not evaluate without a human?

Whether a summary is safe to act on in a specific clinical context.

Every metric in our evaluation measures whether information is present or absent
in the summary relative to the source record. But clinical safety is not just
about information presence. It is about whether the right physician, in the right
consultation context, with the right prior knowledge, would be appropriately
informed or dangerously misled by this specific summary.

An LLM judge can check whether the ACE inhibitor contradiction appears in
Case 4. But it cannot assess whether the summary would lead a cardiologist
who already knows this patient to overlook something they would otherwise catch.
It cannot assess whether the DNR request framing is appropriate given the family
dynamics. These judgments require a human physician who knows the patient, knows
the clinical context, and bears professional responsibility for the outcome.
This is precisely why our recommendation included a mandatory structured clinical
pilot with real physician review before deployment.
