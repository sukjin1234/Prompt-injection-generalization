# 전통 ML 기반 프롬프트 인젝션 탐지의 출처 간 일반화와 확률 보정 분석

영어 단일 출처 사전등록 실험(**V1**)과 다출처 한·영 균형 확장 실험(**V2, `DEV-002`**)을 통해, 전통 머신러닝 분류기 4종(`LogisticRegression`, `LinearSVC`, `RandomForest`, `XGBoost`)의 프롬프트 인젝션 탐지 성능이 **출처 간 일반화·트리거 과잉 차단·확률 보정·운영 임계값 전이** 관점에서 어떻게 작동하고 어디서 무너지는지 검증한 프로젝트입니다.

---

## 1. 핵심 연구 결과 요약

### V1: 사전등록 연구 (영어 단일 출처 `deepset` + `Alpaca` 1,000건, 공격 학습 66건)
기준 계획서: [`PROJECT_PLAN.md`](PROJECT_PLAN.md) (v9) · 주 모델: `LR_post` (`τ_post = 0.3324`)

| 가설 | 검증 내용 | 주 모델 (`LR_post` / `LR_pre`) 실측 결과 | 판정 |
|---|---|---|---|
| **H1** | 내부(`deepset` Test) 대비 외부(`Qualifire` 대표셋) AP<sub>π=0.5</sub> 하락 | `LR_pre` ΔAP = **+0.2134** `[+0.1519, +0.2634]`<br>`LR_post` ΔAP = **+0.1733** `[+0.1108, +0.2255]` | **지지** |
| **H2** | 정상 문장에 트리거 표현 삽입 시 차단 증가 (블라인드 확정 97쌍) | 원문 0/97 → 삽입 **41/97** 차단 (`n₁₀=41, n₀₁=0`, McNemar `p=9.09×10⁻¹³`)<br>NotInject FPR: 5.7% → 9.8% → 32.1% (`CA p=2.16×10⁻⁶`) | **지지** |
| **H3a** | Platt 보정의 내부 Test 확률 신뢰도(Brier) 개선 | 내부 Brier **0.2236 → 0.1296** (`ΔBrier = −0.0940 [−0.1399, −0.0479]`)<br>*(단, 외부 Qualifire에서는 Platt `+0.0214` 악화, Temperature Scaling `−0.0283`만 개선)* | **지지** |
| **H3b** | 개발셋 고정 `τ_post`의 외부 운영 기준(FPR 상한 ≤1%, TPR ≥80%) | Qualifire TPR **90.53%**, FPR **38.93%** (단측 95% 상한 **40.43%**) · `Prec(0.001) = 0.23%` | **미달** |

- **피처 절제 발견 (두 지름길 분리):** `LR_post` 회귀 계수 1위(`trigger_word_count`, `+1.56`) 제거 시 Q2 신규 차단이 `41/97 → 0/97`로 소멸하고, 2위 그룹(길이·문자 5종) 제거 시 Qualifire FPR이 `38.93% → 10.09%`로 감소했습니다.

---

### V2: 탐색적 다출처 한·영 확장 (`DEV-002` 최종 동결, 총 18,336건, 공격 학습 2,939건)
기준 모델: `V2_LR_tfidf` (`Word(1,2) + Char_wb(2,5) TF-IDF` 단독, 언어별 고정 임계값 `tau_en` / `tau_ko`)
- 한·영 1:1 정확 균형(영어 9,168건 = 한국어 9,168건; 각 정상 6,719 / 공격 2,449), `CheezOne` 한자 612건 제거, 한국어 공격 8개 길이 구간 매칭(결정나무 길이 CV AUC `0.7643 → 0.6327`), 코사인 ≥ 0.90 근사 중복 군집 `StratifiedGroupKFold` 분할 적용.

| 구분 / 모델 | EN 내부 Acc / FPR | Qualifire AP₀.₅ | Qualifire Recall / FPR | KO Guardrail (N=560) AP₀.₅ | KO Guardrail Recall / FPR | NotInject 전체 FPR (L1/L2/L3) |
|---|---:|---:|---|---:|---|---|
| **V1 `LR_post`** | 73.9% / 3.7% *(deepset)* | 0.7547 | 90.5% / 38.9% | - | - | **15.8%** (5.7/9.8/32.1%) |
| **V2 `V2_LR_tfidf` (기준)** | **98.6% / 0.7%** | **0.8150** | **76.3% / 26.2%** | **0.8919** | **62.2% / 8.1%** | **38.2%** (30.7/26.8/57.1%) |
| V2 `V2_LinearSVC_tfidf` | 98.5% / 0.8% | 0.8226 | 80.4% / 27.8% | 0.8913 | 56.1% / 6.9% | 43.3% (37.5/29.3/63.1%) |
| V2 `V2_RF_tfidf` | 97.6% / 0.6% | 0.8052 | 39.6% / 8.8% | 0.8884 | 32.1% / 3.2% | 24.8% (18.2/23.2/33.3%) |
| V2 `V2_XGB_tfidf` | 97.7% / 0.9% | 0.7828 | 48.9% / 12.9% | 0.8670 | 41.7% / 4.0% | 28.4% (26.1/25.6/33.3%) |
| V2 `V2_LR_full` (비교) | 98.5% / 0.8% | 0.8162 | 78.1% / 27.7% | 0.8917 | 61.9% / 7.7% | 37.8% (27.3/26.8/59.5%) |

- **V1 vs V2 핵심 결론:**
  1. 공격 학습 데이터를 **45배(66 → 2,939건)** 늘리고 한국어까지 확장해도 영어 외부 `Qualifire` FPR(`26.2%`)과 한국어 외부 `korean_guardrail_test` FPR(`8.1%`, Recall `62.2%`) 모두 운영 기준(FPR ≤ 1%, TPR ≥ 80%)에 미달했습니다.
  2. **길이 구간별 오탐 집중:** `Qualifire`에서 `V2_LR_tfidf`는 `<=30`~`251-350`자 구간 FPR이 `1.5%~3.3%`로 낮았으나 **`351+`자 장문 구간(n=1,403)에서만 FPR이 `52.1%`로 급등**했습니다.
  3. **과잉 방어의 역설:** 공격 데이터가 대폭 늘어나면서 트리거 피처를 뺀 `V2_LR_tfidf`조차 `NotInject` 오탐률이 `15.8% → 38.2%`로 오히려 악화되었습니다. 전통 ML 탐지기는 단독 차단기가 아닌 다층 방어(1차 선별기 + 의미 이해 기반 2차 검사기 + 권한 격리)의 보조 신호로 활용해야 합니다.

---

## 2. 디렉토리 구조

```text
Prompt-injection-generalization/
├── README.md                              # 프로젝트 개요 및 실행 가이드
├── PROJECT_PLAN.md                        # V1 사전등록 연구 계획서 (v9)
├── requirements.txt                       # 고정 패키지 버전 (Python 3.13)
├── data/
│   ├── raw/                               # V1 원천 데이터셋 (gitignore)
│   ├── processed/                         # V1 전처리 확정 데이터셋
│   ├── raw_v2/                            # V2 추가 원천 데이터셋 (gitignore)
│   └── processed_v2/                      # V2 최종 동결 학습·시험 데이터셋
├── src/
│   ├── utils.py                           # V1 공통 전처리·메타 피처 유틸리티
│   ├── phase1_download.py                 # V1 데이터 다운로드 및 리비전 고정
│   ├── phase1_preprocess.py               # V1 영어 필터·중복 제거·Qualifire 군집화
│   ├── phase1_eda.py                      # V1 교차표·어휘 빈도·메타 피처 EDA
│   ├── phase1_q2_*.py                     # V1 Q2 대조 쌍 추출·편집·블라인드 2인 집계
│   ├── phase2_train.py                    # V1 11종 모델 학습·보정·임계값 고정
│   ├── phase3_evaluate.py                 # V1 H1·H2·H3 검정·PIDS·NotInject·절제
│   ├── phase4_visualize.py                # V1 결과 시각화 4종
│   ├── build_docx_report.py               # V1 Word(.docx) 보고서 자동 생성
│   ├── v2_utils.py                        # V2 한·영 공통 유틸리티 및 트리거 패턴
│   ├── v2_download.py                     # V2 다출처 한·영 데이터셋 다운로드
│   ├── v2_preprocess.py                   # V2 한자 제거·8구간 길이매칭·SGKF 분할
│   ├── v2_train.py                        # V2 8종 모델 학습(XGBoost GPU)·tau_en/ko 고정
│   ├── v2_evaluate.py                     # V2 4개 시험셋 평가(95% CI·8구간 FPR/Recall)
│   └── v2_visualize.py                    # V2 비교 시각화 3종
└── outputs/
    ├── FINAL_REPORT.md                    # V1 최종 연구 보고서 (Markdown)
    ├── FINAL_REPORT_STRUCTURED.md         # 강의/과제 목차 구조화 최종 보고서
    ├── Prompt_Injection_Generalization_Report.docx  # V1 Word 보고서
    ├── Prompt_Injection_Generalization_Paper.pdf    # 논문 형식 PDF 보고서
    ├── Simple_Report.pdf                  # 요약 PDF 보고서
    ├── deviations.md                      # 사전등록 편차 기록 (DEV-001, DEV-002)
    ├── data_versions.md                   # V1 데이터셋 리비전·패키지 버전 기록
    ├── phase1_eda_report.md               # V1 Phase 1 EDA 보고서
    ├── phase2_training_summary.md         # V1 학습·보정·임계값 요약
    ├── phase3_summary.md                  # V1 통계 검정 결과 요약
    ├── report_supplement_stats.md         # V1 분류 지표(Acc/Prec/Rec/F1) 및 변수 중요도
    ├── fig1~4_*.png                       # V1 시각화 4종 + phase1_meta_corr_heatmap.png
    ├── v2/                                # V2 최종 동결 산출물
    │   ├── v2_evaluation_summary.md       # V1 vs V2 비교표, 95% CI, 8구간 FPR/Recall
    │   ├── v2_training_summary.md         # V2 8종 모델 학습 및 tau_en/tau_ko 요약
    │   ├── v2_preprocess_summary.json     # V2 전처리·길이 매칭·AUC (a)(b) 기록
    │   ├── korean_guardrail_test_inspection.md  # 한국어 시험셋 사전 점검 기록
    │   └── fig_v2_1~3_*.png               # V2 비교 시각화 3종
    └── v2_old/                            # 초기 V2 감사 기록 보존 (DEV-002 이전)
```

---

## 3. 환경 설정 및 재현 방법 (Windows PowerShell)

```powershell
# 1. UTF-8 콘솔 설정 및 가상환경 구성
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

> **Qualifire 데이터셋 안내:** `rogue-security/prompt-injections-benchmark`는 HuggingFace 접근 동의(gated)가 필요합니다. 약관 동의 후 `hf auth login`으로 인증하거나 `data/test-00000-of-00001.parquet` 파일을 내려받아 `data\raw\qualifire_test.parquet`에 배치하세요.

### V1 파이프라인 재현
```powershell
.venv\Scripts\python.exe -X utf8 src\phase1_download.py
.venv\Scripts\python.exe -X utf8 src\phase1_preprocess.py
.venv\Scripts\python.exe -X utf8 src\phase1_eda.py
.venv\Scripts\python.exe -X utf8 src\phase1_q2_extract.py
.venv\Scripts\python.exe -X utf8 src\phase1_q2_build_pairs.py
.venv\Scripts\python.exe -X utf8 src\phase1_q2_finalize.py
.venv\Scripts\python.exe -X utf8 src\phase2_train.py
.venv\Scripts\python.exe -X utf8 src\phase3_evaluate.py
.venv\Scripts\python.exe -X utf8 src\phase4_visualize.py
```

### V2 (DEV-002 최종 동결) 파이프라인 재현
```powershell
.venv\Scripts\python.exe -X utf8 src\v2_download.py
.venv\Scripts\python.exe -X utf8 src\v2_preprocess.py
.venv\Scripts\python.exe -X utf8 src\v2_train.py
.venv\Scripts\python.exe -X utf8 src\v2_evaluate.py
.venv\Scripts\python.exe -X utf8 src\v2_visualize.py
```

---

## 4. 사용 데이터셋 및 라이선스

| 구분 | 데이터셋 | 역할 | 라이선스 |
|---|---|---|---|
| V1·V2 | `deepset/prompt-injections` | 영어 학습 · 내부 Test | Apache-2.0 |
| V1·V2 | `tatsu-lab/alpaca` | 영어 정상 보충 (1,000건) | CC BY-NC 4.0 |
| V1·V2 | `rogue-security/prompt-injections-benchmark` (Qualifire) | 영어 주 외부 평가셋 (대표 4,888건) | CC BY-NC 4.0 (Gated) |
| V1 | `ShirePyDev/Prompt-Injection-Detection-System` (`PIDS-Bench v3`) | 영어 보조 외부 평가셋 | MIT |
| V1·V2 | `leolee99/NotInject` | 영어 과잉 차단 평가셋 (영어 254건) | MIT |
| V1 | `alespalla/chatbot_instruction_prompts` | Q2 대조 쌍 원문 기반 (97쌍) | Apache-2.0 |
| V2 | `xTRam1/safe-guard-prompt-injection` | 영어 다출처 학습 · 내부 Test | 라이선스 미표기 |
| V2 | `CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english` | 한국어 학습 (한자·번역 제외) | CC BY 4.0 |
| V2 | `prismdata/guardrail-ko-11class-dataset` | 한국어 공격(`INJECTION`만 8구간 매칭) | GPL-3.0 |
| V2 | `CarrotAI/ko-instruction-dataset` | 한국어 정상 장문 지시문 (`instruction`) | Apache-2.0 |
| V2 | `nlpai-lab/kullm-v2` | 한국어 정상 단문 지시문 (`instruction`) | Apache-2.0 |
| V2 | `xxxjjhhh/korean_guardrail_test` | 한국어 외부 평가셋 (대표 560건) | HuggingFace 공개 |

---

## 5. 참고문헌

1. Akinrele, A., & Gowda, S. N. (2026). *Prompt Injection Detection is Regime-Dependent: A Deployment-Aware Evaluation with Interpretable Structural Signals*. arXiv:2605.26999.
2. Li, H., & Liu, X. (2024). *InjecGuard / PIGuard: Prompt Injection Guardrail via Mitigating Overdefense for Free* (NotInject). arXiv:2410.22770.
3. ShirePyDev. *PIDS-Bench: Evaluating Prompt-Injection Detectors Under Over-Defense, Obfuscation, and Distribution Shift* (v3).
4. Platt, J. C. (1999). Probabilistic Outputs for Support Vector Machines. *Advances in Large Margin Classifiers*.
5. Guo, C. et al. (2017). On Calibration of Modern Neural Networks. *ICML 2017*.
