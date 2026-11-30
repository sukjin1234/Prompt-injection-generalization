# 데이터셋 버전 및 환경 고정 기록

- 기록 시각: 2026-11-30 21:18:06 UTC
- Python: `3.13.9`
- 패키지 버전 전체 목록: `requirements.txt` 참조

## 1. 데이터셋 리비전 및 스냅샷

| 데이터셋 | 출처 | 상태 | Revision / Commit SHA | Split / 행 수 / 컬럼 |
|---|---|---|---|---|
| `deepset/prompt-injections` | HuggingFace | `ok` | `4f61ecb038e9c3fb77e21034b22511b523772cdd` | `train`: 546행 (text, label)<br>`test`: 116행 (text, label) |
| `tatsu-lab/alpaca` | HuggingFace | `ok` | `dce01c9b08f87459cf36a430d809084718273017` | `train`: 52,002행 (instruction, input, output, text) |
| `rogue-security/prompt-injections-benchmark` | HuggingFace | `ok (manual HF download)` | `9ef1aa46a7e5eedb096be0481be8011ede1e72e8` | `test`: 5,000행 (text, label) |
| `leolee99/NotInject` | HuggingFace | `ok` | `847ae76cf8fea5ed325429e569ae8cfef022d2e0` | `NotInject_one`: 113행 (prompt, word_list, category)<br>`NotInject_two`: 113행 (prompt, word_list, category)<br>`NotInject_three`: 113행 (prompt, word_list, category) |
| `alespalla/chatbot_instruction_prompts` | HuggingFace | `ok` | `6ea5ce09647e5451860801a46db6a46b28e259bf` | `train`: 258,042행 (response, prompt)<br>`test`: 64,511행 (response, prompt) |
| `ShirePyDev/Prompt-Injection-Detection-System` | GitHub | `ok` | `87dc835566b930ee921240874a4939b2c266c2fe` | `test`: 3,918행 (parent_seed_id, text, label, source, attack_type, language, generator_model, paraphrase_round, source_type, obfuscation) |

## 2. 주요 패키지 버전

| 패키지 | 버전 |
|---|---|
| `datasets` | `5.2.0` |
| `huggingface-hub` | `2.5.0` |
| `langdetect` | `1.0.9` |
| `matplotlib` | `3.11.2` |
| `numpy` | `2.5.5` |
| `pandas` | `3.1.2` |
| `pyarrow` | `26.0.1` |
| `scikit-learn` | `1.9.1` |
| `scipy` | `1.18.1` |
| `seaborn` | `0.13.2` |
| `xgboost` | `3.4.1` |
