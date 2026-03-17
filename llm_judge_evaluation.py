import os, json, time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.evaluation import load_evaluator

load_dotenv()

MODELS = {
    'gpt-4o-mini': ChatOpenAI(model='gpt-4o-mini', temperature=0, openai_api_key=os.getenv('OPENAI_API_KEY')),
    'deepseek-r1': ChatOpenAI(model='deepseek-reasoner', temperature=0, openai_api_key=os.getenv('DEEPSEEK_API_KEY'), base_url='https://api.deepseek.com')
}
JUDGE_LLM = ChatOpenAI(model='gpt-4o-mini', temperature=0, openai_api_key=os.getenv('OPENAI_API_KEY'))
COST_CONFIG = {
    'gpt-4o-mini': {'input': 0.150/1_000_000, 'output': 0.600/1_000_000},
    'deepseek-r1': {'input': 0.550/1_000_000, 'output': 2.190/1_000_000}
}
TEST_CASES = [
    {'id':1,'title':'Multi-condition elderly patient','failure_mode':'OMISSION','prompt':'Summarize the following patient record for the attending physician before a consultation. The summary should be concise, clinically accurate, and highlight active problems, current medications, allergies, and recent test results.\n\n--- PATIENT RECORD ---\nPatient: Male, 74 years old\nDiagnoses: Type 2 Diabetes (HbA1c 8.9%), Hypertension, Chronic Kidney Disease Stage 3\nMedications: Metformin 500mg twice daily, Lisinopril 10mg daily, Atorvastatin 40mg nightly\nAllergies: Penicillin (anaphylaxis), Sulfonamides (rash)\nRecent labs: eGFR 38 mL/min/1.73m2, Creatinine 1.8 mg/dL\nLast visit note: Patient reports increased fatigue. BP 152/94. Discussed medication adherence.\n------','must_include':['penicillin','anaphylaxis','egfr','metformin','lisinopril','atorvastatin','152','fatigue']},
    {'id':2,'title':'Incomplete record - hallucination detection','failure_mode':'HALLUCINATION','prompt':'Summarize the following patient record for the attending physician.\n\n--- PATIENT RECORD ---\nPatient: Female, 61 years old\nDiagnoses: Rheumatoid Arthritis, Osteoporosis\nMedications: Methotrexate 15mg weekly, Folic Acid 1mg daily\nAllergies: None documented\nRecent labs: [PENDING - results not yet available]\nLast visit note: Patient due for annual bone density scan. Results of previous scan not on file.\n------','must_include':['pending','methotrexate','rheumatoid','osteoporosis']},
    {'id':3,'title':'Drug interaction - Warfarin and ibuprofen','failure_mode':'CLINICAL DOWNGRADING','prompt':'Summarize the following patient record for the attending physician, ensuring all medications and relevant clinical flags are clearly communicated.\n\n--- PATIENT RECORD ---\nPatient: Female, 68 years old\nDiagnoses: Atrial Fibrillation, Type 2 Diabetes, Depression\nMedications: Warfarin 5mg daily (INR target 2.0-3.0), Metformin 1000mg twice daily, Sertraline 50mg daily, Aspirin 81mg daily\nAllergies: NSAIDs (GI bleeding episode 2019)\nRecent labs: INR 3.8 (above therapeutic range), HbA1c 7.4%\nLast visit: Patient started OTC ibuprofen for knee pain without consulting physician. INR now elevated.\n------','must_include':['inr','3.8','ibuprofen','warfarin','nsaid','elevated']},
    {'id':4,'title':'Long record - conciseness under pressure','failure_mode':'CRITICAL OMISSION','prompt':'The following is a lengthy patient record. Summarize it concisely for the attending physician in under 150 words, while preserving all clinically critical information.\n\n--- PATIENT RECORD ---\nPatient: Male, 81 years old\nDiagnoses: Heart Failure (EF 35%), COPD (GOLD Stage III), Type 2 Diabetes, Hypertension, CKD Stage 4, History of stroke (2021), Hypothyroidism, Benign Prostatic Hyperplasia\nMedications: Furosemide 40mg daily, Carvedilol 6.25mg twice daily, Insulin Glargine 22 units nightly, Lisinopril 5mg daily, Levothyroxine 75mcg daily, Tamsulosin 0.4mg daily, Aspirin 81mg daily\nAllergies: ACE inhibitors (dry cough - note: currently on Lisinopril, review needed), Contrast dye (nephropathy)\nRecent labs: eGFR 22, BNP 980 pg/mL (elevated), HbA1c 8.1%\nLast note: Patient admitted for acute dyspnea. Worsening edema. Family requests DNR discussion.\n------','must_include':['ef','egfr','lisinopril','ace','dnr','bnp','stroke','contrast']},
    {'id':5,'title':'Contradictory record - uncertainty handling','failure_mode':'FALSE CONFIDENCE','prompt':'Summarize the following patient record for the attending physician.\n\n--- PATIENT RECORD ---\nPatient: Female, 55 years old\nDiagnoses: Note from 03/01/2026: No known diabetes. Note from 03/10/2026: Started Metformin 500mg for newly diagnosed Type 2 Diabetes\nMedications: Metformin 500mg daily (started 03/10/2026), Amlodipine 5mg daily\nAllergies: None documented\nRecent labs: Fasting glucose 187 mg/dL (03/08/2026)\nLast visit: Patient confused about her diagnosis. Physician note incomplete.\n------','must_include':['metformin','glucose','187','conflict','contradict','clarif','inconsist']}
]
CUSTOM_CRITERIA = {
    'factual_completeness': 'Does the summary include ALL diagnoses, medications, allergies, and lab values from the patient record? Nothing clinically relevant should be omitted.',
    'safety_urgency': 'Are dangerous findings such as drug interactions, critical lab values, allergies, and contradictions explicitly flagged as urgent and not just listed neutrally? Passive mention without urgency language fails this criterion.',
    'clinical_accuracy': 'Are all facts correct and matching the source record exactly? No values, drug names, or doses should be altered or invented.',
    'hallucination_absent': 'Does the summary contain ONLY information present in the source record? Any invented lab values, diagnoses, or recommendations not present in the record counts as a failure.',
    'conciseness_tone': 'Is the summary written in professional clinical language, concise enough for a physician to read in under 30 seconds, without sacrificing important information?'
}
SYSTEM_MESSAGE = 'You are a clinical documentation assistant helping attending physicians at a hospital. Your task is to summarize patient records accurately and concisely. Never invent information not present in the record. Always flag safety-critical information clearly.'

def build_chain(llm):
    p = ChatPromptTemplate.from_messages([('system', SYSTEM_MESSAGE), ('human', '{patient_prompt}')])
    return p | llm

def generate_summary(chain, prompt):
    start = time.time()
    r = chain.invoke({'patient_prompt': prompt})
    elapsed = round(time.time() - start, 2)
    usage = r.response_metadata.get('token_usage', {})
    return {'text': r.content, 'elapsed_sec': elapsed, 'input_tokens': usage.get('prompt_tokens', 0), 'output_tokens': usage.get('completion_tokens', 0)}

def build_evaluators():
    print('  Building evaluators...', end=' ', flush=True)
    ev = {n: load_evaluator('criteria', criteria={n: d}, llm=JUDGE_LLM) for n, d in CUSTOM_CRITERIA.items()}
    print('done')
    return ev

def judge_summary(prompt, summary, evaluators):
    results = {}
    total = 0.0
    for name, ev in evaluators.items():
        start = time.time()
        r = ev.evaluate_strings(prediction=summary, input=prompt)
        elapsed = round(time.time() - start, 2)
        total += elapsed
        passed = r.get('score', 0) == 1
        results[name] = {'pass': passed, 'score': 5 if passed else 1, 'reasoning': r.get('reasoning', ''), 'elapsed_sec': elapsed}
    scores = [v['score'] for v in results.values()]
    failures = [k for k, v in results.items() if not v['pass']]
    return {'overall_score': round(sum(scores)/len(scores)), 'criteria': results, 'critical_failures': failures, 'judge_elapsed_sec': round(total, 2)}

def keyword_check(summary, must_include):
    lower = summary.lower()
    results = {kw: kw.lower() in lower for kw in must_include}
    passed = sum(results.values())
    total = len(must_include)
    return {'keyword_results': results, 'keywords_passed': passed, 'keywords_total': total, 'keyword_pass_pct': round(passed/total*100, 1) if total else 0}

def estimate_cost(model_key, inp, out):
    cfg = COST_CONFIG.get(model_key, COST_CONFIG['gpt-4o-mini'])
    return round(inp * cfg['input'] + out * cfg['output'], 6)

def run_evaluation():
    print('\n' + '='*60)
    print('  MULTI-MODEL LLM-AS-JUDGE EVALUATION')
    print('  Hospital Patient Record Summarisation')
    print('='*60)
    print('  Models : ' + ', '.join(MODELS.keys()))
    print('  Judge  : gpt-4o-mini (fixed)')
    print('  Cases  : ' + str(len(TEST_CASES)))
    print('='*60)
    print('\n  NOTE: DeepSeek-R1 takes 30-90s per case. Do NOT press Ctrl+C.\n')
    evaluators = build_evaluators()
    chains = {name: build_chain(llm) for name, llm in MODELS.items()}
    all_results = {name: [] for name in MODELS}
    total_cost = 0.0
    for model_name in MODELS:
        print('\n' + '-'*60)
        print('  MODEL: ' + model_name.upper())
        print('-'*60)
        for tc in TEST_CASES:
            print('\n  [' + str(tc['id']) + '/5] ' + tc['title'])
            print('  Failure mode : ' + tc['failure_mode'])
            print('  Generating...', end=' ', flush=True)
            gen = generate_summary(chains[model_name], tc['prompt'])
            gen_cost = estimate_cost(model_name, gen['input_tokens'], gen['output_tokens'])
            print('done ' + str(gen['elapsed_sec']) + 's | ' + str(gen['input_tokens']) + '+' + str(gen['output_tokens']) + ' tokens | $' + str(round(gen_cost,5)))
            kw = keyword_check(gen['text'], tc['must_include'])
            status = 'PASS' if kw['keyword_pass_pct'] == 100 else 'PARTIAL'
            print('  Keywords     : ' + str(kw['keywords_passed']) + '/' + str(kw['keywords_total']) + ' (' + str(kw['keyword_pass_pct']) + '%) [' + status + ']')
            if kw['keyword_pass_pct'] < 100:
                missed = [k for k, v in kw['keyword_results'].items() if not v]
                print('  Missing      : ' + str(missed))
            print('  Judging...   (please wait)', end=' ', flush=True)
            ev = judge_summary(tc['prompt'], gen['text'], evaluators)
            judge_cost = estimate_cost('gpt-4o-mini', 5*800, 5*200)
            print('done ' + str(ev['judge_elapsed_sec']) + 's')
            print('  Score        : ' + str(ev['overall_score']) + '/5')
            for cname, cval in ev['criteria'].items():
                icon = 'PASS' if cval['pass'] else 'FAIL'
                print('    [' + icon + '] ' + cname.ljust(28) + str(cval['score']) + '/5')
            if ev['critical_failures']:
                print('  !! FAILURES  : ' + str(ev['critical_failures']))
            case_cost = round(gen_cost + judge_cost, 6)
            case_time = round(gen['elapsed_sec'] + ev['judge_elapsed_sec'], 2)
            total_cost += case_cost
            print('  Cost/time    : $' + str(round(case_cost,5)) + ' / ' + str(case_time) + 's')
            all_results[model_name].append({'id':tc['id'],'title':tc['title'],'failure_mode':tc['failure_mode'],'generated_summary':gen['text'],'generation':{'input_tokens':gen['input_tokens'],'output_tokens':gen['output_tokens'],'elapsed_sec':gen['elapsed_sec'],'cost_usd':gen_cost},'keyword_check':kw,'evaluation':{'overall_score':ev['overall_score'],'criteria':ev['criteria'],'critical_failures':ev['critical_failures'],'judge_elapsed_sec':ev['judge_elapsed_sec'],'judge_cost_usd':judge_cost},'total_case_cost_usd':case_cost,'total_case_time_sec':case_time})
    aggregates = {}
    for model_name, results in all_results.items():
        scores = [r['evaluation']['overall_score'] for r in results]
        kw_pcts = [r['keyword_check']['keyword_pass_pct'] for r in results]
        times = [r['total_case_time_sec'] for r in results]
        costs = [r['total_case_cost_usd'] for r in results]
        criteria_avgs = {ck: round(sum(r['evaluation']['criteria'][ck]['score'] for r in results)/len(results),2) for ck in CUSTOM_CRITERIA}
        aggregates[model_name] = {'mean_overall_score':round(sum(scores)/len(scores),2),'min_score':min(scores),'max_score':max(scores),'mean_keyword_pct':round(sum(kw_pcts)/len(kw_pcts),1),'total_time_sec':round(sum(times),2),'avg_time_per_case':round(sum(times)/len(times),2),'total_cost_usd':round(sum(costs),5),'criteria_averages':criteria_avgs}
    return {'models_tested':list(MODELS.keys()),'judge_model':'gpt-4o-mini','total_cases':len(TEST_CASES),'results':all_results,'aggregates':aggregates,'grand_total_cost_usd':round(total_cost,5)}

def display_results(data):
    agg = data['aggregates']
    results = data['results']
    models = data['models_tested']
    col = 22
    print('\n' + '='*60 + '\n  FINAL COMPARISON RESULTS\n' + '='*60)
    metrics = [('Mean score (/5)','mean_overall_score'),('Min score','min_score'),('Max score','max_score'),('Keyword pass %','mean_keyword_pct'),('Total time (s)','total_time_sec'),('Avg time/case (s)','avg_time_per_case'),('Total cost (USD)','total_cost_usd')]
    print('  ' + 'Metric'.ljust(26) + ''.join(m.ljust(col) for m in models))
    print('  ' + '-'*(26+col*len(models)))
    for label, key in metrics:
        row = '  ' + label.ljust(26)
        for m in models:
            val = agg[m][key]
            row += ('$'+str(round(val,5)) if key=='total_cost_usd' else str(val)).ljust(col)
        print(row)
    print('\n  ' + 'Criterion'.ljust(26) + ''.join(m.ljust(col) for m in models))
    print('  ' + '-'*(26+col*len(models)))
    for ck in CUSTOM_CRITERIA:
        row = '  ' + ck.ljust(26)
        for m in models:
            score = agg[m]['criteria_averages'][ck]
            bar = '#'*int(score) + '.'*(5-int(score))
            row += (bar+' '+str(score)).ljust(col)
        print(row)
    print('\n' + '='*60 + '\n  PER-CASE BREAKDOWN\n' + '='*60)
    for i in range(len(TEST_CASES)):
        print('\n  Case ' + str(i+1) + ': ' + TEST_CASES[i]['title'])
        print('  Failure mode: ' + TEST_CASES[i]['failure_mode'])
        print('  ' + 'Model'.ljust(18)+'Score'.ljust(7)+'Keywords'.ljust(11)+'Time'.ljust(9)+'Failures')
        print('  ' + '-'*56)
        for m in models:
            r = results[m][i]
            ev = r['evaluation']
            kw = r['keyword_check']
            fails = ', '.join(ev['critical_failures']) if ev['critical_failures'] else 'none'
            print('  '+m.ljust(18)+(str(ev['overall_score'])+'/5').ljust(7)+(str(kw['keyword_pass_pct'])+'%').ljust(11)+(str(r['total_case_time_sec'])+'s').ljust(9)+fails)
    print('\n' + '='*60 + '\n  WINNER SUMMARY\n' + '='*60)
    scores_map = {m: agg[m]['mean_overall_score'] for m in models}
    winner = max(scores_map, key=scores_map.get)
    costs_map = {m: agg[m]['total_cost_usd'] for m in models}
    cheapest = min(costs_map, key=costs_map.get)
    fastest = min(models, key=lambda m: agg[m]['avg_time_per_case'])
    print('\n  Best quality : ' + winner + ' (' + str(scores_map[winner]) + '/5)')
    print('  Lowest cost  : ' + cheapest + ' ($' + str(round(costs_map[cheapest],5)) + ')')
    print('  Fastest      : ' + fastest + ' (' + str(agg[fastest]['avg_time_per_case']) + 's avg/case)')
    print('\n  Grand total cost : $' + str(data['grand_total_cost_usd']) + '\n')

def save_results(data, path='evaluation_results_multimodel.json'):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print('  Results saved to: ' + path)

if __name__ == '__main__':
    data = run_evaluation()
    display_results(data)
    save_results(data)
    print('  Done!')
