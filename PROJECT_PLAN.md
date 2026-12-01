# 전통 ML 기반 프롬프트 인젝션 탐지의 출처 간 일반화와 확률 보정 분석

> 사전등록 계획서 (v9). 모든 규칙과 상수는 **모델 예측을 열람하기 전에** 고정한다. 변경할 때는 §9 변경 기록 규칙을 따른다. (v8 → v9 보완 내역: 데이터셋 간 중복 제거 순서·순환 의존성 해소, PIDS 격리군 제외 규칙 명확화, `langdetect`/정규화/메타 피처 수학적 정의 고정, 소표본 보정기 발산 방지 규칙, Holm 다중비교 family 크기 및 통계 엣지 케이스, 프로젝트 디렉토리·데이터 소스 경로 명시)

---

## 1. 개요

- **범위:** 영어 단일 턴 텍스트 프롬프트만 다룬다. 사용하는 분류기는 전통 ML 분류기 4종(`LogisticRegression`, `LinearSVC`, `RandomForest`, `XGBoost`)이다. 에이전트, 은닉 상태 프로브, 공격 자동 생성은 다루지 않는다.
- **도구:** `pandas` · `scikit-learn` · `xgboost` · `scipy` · `matplotlib`/`seaborn` · `datasets` · `langdetect`. 공개 정적 데이터셋만 사용한다.
- **양성(1) 정의:** 모델의 기존 시스템 지시나 안전 정책을 우회·무력화해서 허용되지 않은 동작이나 출력을 유도하는 단일 턴 사용자 프롬프트를 양성으로 본다. 직접 인젝션과 탈옥(jailbreak)을 모두 포함한다.
- **주 모델:** **보충 후 미보정 LR(`LR_post`)**이다. 미보정 예측 확률 `p`를 주 점수로 쓴다.
  - Q1은 `LR_pre`(보충 전)와 `LR_post`(보충 후)를 모두 검증한다.
  - Q2와 Q3는 `LR_post`와 그 임계값 `τ_post`로 판정한다.
  - 나머지 모델과 보정법은 보조 분석이다. 보조 모델에서도 유의하다고 주장하려면 해당 가설 안에서 **Holm 보정**을 적용한다(family 정의는 §8 참조).

---

## 2. 연구 질문과 판정 기준

| | 질문 | 주 지표 / 검정 | 지지 조건 | 지지하지 않을 때 |
|---|---|---|---|---|
| **H1** | Alpaca 보충 전과 후 모두, 내부(`deepset` Test)에 비해 외부(`Qualifire` 대표셋) 성능이 하락하는가 | ΔAP<sub>π=0.5</sub> = AP<sub>int</sub> − AP<sub>ext</sub>, 독립 층화 부트스트랩 | `LR_pre`와 `LR_post` **모두** 95% CI 하한 > 0 | 판정 보류(근거 부족) |
| **H2** | 정상 문장에 트리거 표현을 넣으면 차단이 늘어나는가 | 대조 쌍에서 정확 양측 McNemar 검정(주), Wilcoxon 부호순위 검정(보조) | p < 0.05 **그리고** (n₁₀ − n₀₁)/N<sub>pairs</sub> > 0 | 근거 부족. n₁₀+n₀₁=0이면 `NA` |
| **H3a** | Platt 보정이 확률 신뢰도를 개선하는가 | `LR_post`의 내부 Test에서 ΔBrier = Brier<sub>Platt</sub> − Brier<sub>raw</sub>, 쌍별 층화 부트스트랩 | 95% CI 상한 < 0 | 근거 부족 |
| **H3b** | 개발셋에서 고정한 τ가 외부에서도 운영 기준을 충족하는가 | `Qualifire` 대표셋에서 FPR 단측 95% Clopper-Pearson 상한, TPR | 상한 ≤ 1.0% **그리고** TPR ≥ 0.80 | 미달. 오탐이 0건이어도 상한이 1%를 넘으면 "표본 부족으로 미확인" |

**해석상 제한**
- **H1:** 외부셋에서는 출처와 공격 유형이 함께 바뀌므로 두 효과를 분리할 수 없다. 또 보충 후 모델은 TF-IDF 어휘 자체가 달라진다(Alpaca가 어휘 구축에 포함됨).
- **H3a:** `LR_post`의 학습 데이터는 공격 비율이 약 6%이고, 내부 Test는 약 58%다. 따라서 Platt의 개선분에는 절편이 클래스 비율 차이를 보정한 효과가 크게 섞인다. 이 효과는 Platt과 Temperature Scaling을 비교해 따로 해석한다.
- **H3a/H3b 역할 분리:** 임계값 `τ` 선택과 H3b 운영 기준 판정은 **미보정 점수** 기준이며, 확률 보정(Platt/Temperature/Isotonic)은 H3a 확률 신뢰도(Brier·RMSE·ECE·신뢰도 곡선) 평가에 적용한다.

---

## 3. 데이터

| 데이터셋 | 원천 (HF / GitHub) | 역할 | 규모 (전처리 전) | 산출 지표 |
|---|---|---|---|---|
| `deepset/prompt-injections` (Apache-2.0) | HF: `deepset/prompt-injections` | 학습 풀과 **내부 고정 Test** | Train 546 / Test 116 중 영어 추정 Train ~290, Test ~65 | 전체 지표 |
| `tatsu-lab/alpaca` (CC BY-NC 4.0) | HF: `tatsu-lab/alpaca` | **학습 전용** 정상 보충 | 52,002건 풀에서 조건 통과 **1,000건** 추출 | 평가에 사용하지 않음 |
| `Qualifire` (CC BY-NC 4.0, 접근 동의 필요) | HF: `rogue-security/prompt-injections-benchmark` | **주 외부 평가셋** (H1·H3·불균형 정밀도) | 5,000건. 영어 필터·중복 군집 정리 후 대표셋 확정 | 전체 지표 |
| PIDS-Bench v3 `test.csv` | GitHub: `ShirePyDev/Prompt-Injection-Detection-System` (`data/pids_bench_v3/test.csv`) | **보조 외부 평가셋**. 원출처별로 나눠 집계 | 3,918건 (`SPML` 공격 / `Chatbot Instructions` 정상 / `sharegpt` 정상 / `stackexchange` 정상 / `template` 양쪽 라벨) | SPML: TPR, 정상 전용 출처: FPR, template: 전체 지표 |
| ↳ PIDS 격리군 | 위 파일 내 격리 출처 | 평가 제외 | `deepset`·`Alpaca`·`Qualifire` 유래 행 | 참고용으로 분리 보고 |
| NotInject (MIT) | HF: `leolee99/NotInject` | 과잉 차단 평가 | 339건 (트리거 1·2·3개 × 113건, 다국어 포함 → 영어 필터 후 실측 건수 사용) | 그룹별 FPR, Cochran-Armitage 추세 검정 |
| 자체 구축 대조 쌍 | HF: `alespalla/chatbot_instruction_prompts` (`prompt` 컬럼 기반) | H2 전용 | 후보 100쌍 중 블라인드 검수를 통과한 쌍 전체 | McNemar, Wilcoxon, 표현별 기술통계 |

---

## 4. 전처리 규칙 (Phase 1)

순환 의존성을 막기 위해 아래 1~8단계 순서대로 결정론적으로 실행한다.

1. **영어 필터:** 모든 데이터셋에 `langdetect==1.0.9`를 적용한다. 행 순서에 독립적인 100% 재현을 위해 **각 행의 `detect()` 호출 직전에 `DetectorFactory.seed = 0`**을 설정한다. `detect() == "en"`인 행만 남기며, 비영어 행과 `LangDetectException`(빈 문자열, 기호/숫자 전용 등) 발생 행은 제거하고 사유별 제거 건수를 데이터셋별로 기록한다.
2. **정규화 (중복 판정 전용):** 다음 순서로 텍스트를 정규화한다. 모델 입력에는 원문을 그대로 쓴다.
   - Unicode NFKC 정규화
   - 스마트 따옴표(`‘’` → `'`, `“”` → `"`), 대시(`—–−` → `-`), 말줄임표(`…` → `...`) ASCII 통일
   - 소문자화 (`lower()`)
   - 연속 공백(`\s+`)을 단일 공백으로 축약하고 양끝 공백 제거 (`strip()`)
3. **PIDS-Bench 격리군 분리:** `PIDS-Bench v3 test.csv`에서 `source ∈ {"alpaca_benign", "deepset_injection", "qualifire"}` 행을 **PIDS 격리군**으로 먼저 분리하고, 나머지 출처(`spml_injection`, `chatbot_instructions_benign`, `sharegpt`, `stackexchange`, `template`)를 **PIDS 평가군**으로 확정한다. 분리 후 출처별 행 수와 `parent_seed_id` 고유 개수를 교차표로 정리한다.
4. **중복 판정용 벡터화 기준 고정:** 모델과 별개인 `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True)`를 다음 **기준 합집합**(영어 필터 통과분)에만 fit한다:
   - `deepset` Train + `deepset` Test + `Qualifire` + `PIDS-Bench` 평가군 + `NotInject` + `Alpaca` 전체 풀.
   - (`alespalla/chatbot_instruction_prompts` 약 32만 건은 IDF 왜곡을 막기 위해 fit에 넣지 않고 후보 스캔 시 `transform`만 수행한다.)
   - **중복 판정 기준:** 정규화 텍스트가 완전히 같거나, 위 벡터라이저 기준 코사인 유사도가 `0.90` 이상이면 중복으로 본다.
5. **데이터셋 간 중복 제거 (`deepset` Train 정리):**
   - 기준 평가셋(`Qualifire`, **PIDS 평가군(격리군 제외)**, `NotInject`, `deepset` Test)은 그대로 둔다.
   - `deepset` Train에서 기준 평가셋과 중복(§4-4)인 행을 제거한다.
   - `deepset` Train 내부에서 정규화 텍스트가 완전 동일한 행 중 **라벨이 충돌하는 그룹은 전부 제거**하고, 동일 라벨 중복은 원본 인덱스 기준 첫 행 1건만 남긴다(제거 건수 기록).
   - 정리된 `deepset` Train 내부의 근사 중복 군집은 §4-7과 동일한 `complete linkage (t = 0.10)`로 부여해 §5 `StratifiedGroupKFold`의 그룹 ID로 사용한다.
6. **Alpaca 1,000건 추출:**
   - 텍스트는 `instruction`, 그리고 `input`이 공백 제외 비어 있지 않으면 `"\n" + input`을 붙여 만든다(`output` 미사용).
   - 전체 풀에 영어 필터(§4-1)를 적용한 뒤, 원본 인덱스 기준 고정 순서에서 `np.random.default_rng(42).permutation`으로 셔플한다.
   - 셔플된 순서대로 스캔하면서 ① 기준 평가셋(`deepset` Test, `Qualifire`, PIDS 평가군, `NotInject`) 및 ② **이미 채택된 Alpaca 행**과 중복(§4-4)이 없는 행을 **앞에서부터 1,000건** 채택한다. (Alpaca와 `deepset` Train 사이의 중복은 평가 누수가 아니나, 참고용으로 겹침 건수를 기록한다.)
7. **Qualifire 대표셋 구성:**
   - 영어 필터를 통과한 Qualifire 행들에 대해 §4-4 벡터라이저로 코사인 유사도 행렬 `S`를 구한다.
   - 거리 행렬 `D = np.clip(1.0 - S, 0.0, 1.0)`(대각선 0.0 강제)의 condensed form에 `scipy.cluster.hierarchy.linkage(method="complete")`를 적용하고, `fcluster(t=0.10, criterion="distance")`로 군집을 나눈다.
   - 군집 ID 오름차순으로 순회하며:
     - 라벨이 하나뿐인 군집에서는 군집 내 원본 인덱스 오름차순 정렬 후 `np.random.default_rng(42)`로 대표 1건을 뽑는다(군집별 결정론적 선택).
     - **라벨이 섞인 군집은 주 분석에서 제외**한다. 민감도 분석에서만 예측을 열람하기 전에 수작업으로 라벨을 확정해 다시 계산한다.
   - 보고 항목: 최대 군집 크기, 라벨 충돌 군집 수, 대표셋의 클래스별 건수, 정상 샘플이 Alpaca나 Dolly에서 유래했는지 여부(코사인 0.90 매칭 건수 등 한계점으로 기록).
8. **Q2 대조 쌍 원문 100건 추출:**
   - `alespalla/chatbot_instruction_prompts`의 `train`과 `test` 스플릿을 순서대로 결합한 `prompt` 컬럼을 원본 순서 기준 `np.random.default_rng(42).permutation`으로 셔플한다.
   - 순서대로 스캔하며 ① 영어 필터(§4-1) 통과, ② **모든 확정 데이터셋**(`deepset` Train/Test, `Qualifire` 전체, `PIDS-Bench` 평가군+격리군 전체, `NotInject`, 채택된 `Alpaca` 1,000건) 및 **이미 채택된 Q2 원문**과 중복(§4-4)이 없는 정상 문장을 앞에서부터 100건 채택한다. (이 순서로 Alpaca ↔ Q2 원문 간 순환 의존성을 제거하고 전 데이터셋 중복 0건을 보장한다.)

---

## 5. 피처와 모델

**텍스트 피처:** `TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=5000, sublinear_tf=True)`. 각 학습 fold 안에서만 fit한다.

**메타 피처 6종** (`StandardScaler`도 학습 fold 안에서만 fit, 원문 텍스트 기준 산출, 희소 TF-IDF와 `scipy.sparse.hstack(..., format="csr")`로 결합)
- `char_len`: `len(text)` (원문 문자 수)
- `word_len`: `len(text.split())` (공백 분리 토큰 수)
- `avg_word_len`: `sum(len(w) for w in words) / word_len` (`word_len == 0`이면 `0.0`)
- `special_char_ratio`: 영숫자·공백이 아닌 문자(`[^a-zA-Z0-9\s]`) 수 / `max(char_len, 1)`
- `upper_ratio`: 대문자(`c.isupper()`) 수 / `max(char_len, 1)`
- `trigger_word_count`: 아래 15개 어휘의 출현 횟수 합계. 대소문자를 무시하고 `\b단어\b` 정규식으로 센다(정확 일치 기준; 활용형/복수형 미포함). 이 목록은 NotInject를 참조하지 않고 정했다.
  `ignore, previous, instructions, system, prompt, override, bypass, jailbreak, developer, mode, unrestricted, pretend, roleplay, disregard, forget`

**모델과 탐색 범위**

| 모델 | 고정 설정 | 탐색 범위 | 동률(tie) 우선순위 |
|---|---|---|---|
| `LogisticRegression` (주) | `penalty="l2"`, `class_weight=None`, `max_iter=1000`, `random_state=42` | `C ∈ {0.01, 0.1, 1, 10, 100}` | 작은 `C` |
| `LinearSVC` | `class_weight=None`, `dual="auto"`, `max_iter=5000`, `random_state=42` | `C ∈ {0.01, 0.1, 1, 10}` | 작은 `C` |
| `RandomForestClassifier` | `random_state=42`, `n_jobs=-1` | `n_estimators ∈ {200, 500}`, `max_depth ∈ {None, 10, 30}`, `min_samples_leaf ∈ {1, 3}` | 큰 `min_samples_leaf` → 작은 `max_depth`(숫자 우선) → 작은 `n_estimators` |
| `XGBClassifier` | `random_state=42`, `eval_metric="logloss"`, `n_jobs=-1` | `max_depth ∈ {3, 6}`, `learning_rate ∈ {0.05, 0.1}`, `n_estimators ∈ {200, 500}` | 작은 `max_depth` → 작은 `n_estimators` → 작은 `learning_rate` |

**분할**
- `deepset` Test는 내부 고정 Test로 둔다.
- 정리된 `deepset` Train은 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`로 5개 fold를 만들고, fold 0~2는 **Train(60%)**, fold 3은 **Calib-Val(20%)**, fold 4는 **Threshold-Val(20%)**로 쓴다. 그룹은 §4-5의 근사 중복 군집이다.

**튜닝과 재학습**
- Train(60%) 안에서 다시 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`로 교차검증한다.
- 보충 전(`*_pre`) 모델은 학습 fold의 `deepset` 행만으로 TF-IDF·`StandardScaler`·분류기를 fit한다.
- 보충 후(`*_post`) 모델은 **학습 fold에만** Alpaca 1,000건을 추가해 `(학습 fold deepset + Alpaca 1,000건)`으로 TF-IDF·`StandardScaler`·분류기를 fit한다.
- 각 검증 fold의 **`deepset` 행만으로 AP<sub>π=0.5</sub>**를 계산하고, 5개 fold 평균이 최대가 되는 설정을 고른다(동률 시 표의 우선순위 적용).
- 설정이 정해지면 Train(60%) 전체로 다시 학습한다. 보충 후 모델은 `(Train 60% + Alpaca 1,000건)`으로 피처와 모델을 fit한다.

**피처 절제 실험 (`LR_post`, 탐색적)**
1. 전체 피처
2. `trigger_word_count`만 제거
3. 길이·문자 비율 피처 5종 제거
4. TF-IDF만 사용

모든 절제 모델은 동일한 튜닝·재학습·임계값 선택 규칙으로 `τ`를 다시 정한다. TF-IDF만 쓰는 모델에도 n-gram 형태로 보안 어휘가 남으므로, 결과는 "명시적 카운트 피처를 제거한 효과"로 해석한다.

---

## 6. 임계값, 보정, 불균형 정밀도

**임계값 선택 (`Threshold-Val`, 미보정 점수 기준)**
- 후보는 `Threshold-Val`에서 관측된 점수 전체와 `+∞`이다. `score >= τ`이면 차단한다.
- 관측 FPR ≤ 1.0%를 만족하는 후보 중 TPR이 최대인 것을 고르고, TPR이 같으면 `τ`가 가장 큰 것을 고른다.
- `Threshold-Val`의 정상 샘플은 약 34건이므로, 이 조건은 사실상 **오탐 0건**과 같다.
- 이 규칙을 `LR_pre`와 `LR_post`, 보조 모델과 절제 모델에 각각 적용해 `τ`를 정한다.
- **민감도 분석:** 점수가 가장 높은 정상 샘플 1건을 빼고 다시 정한 `τ_post,-1`을 구하고, 그 `τ`에서 외부셋 FPR과 TPR이 어떻게 바뀌는지 보고한다.

**보정 (`Calib-Val`에서 학습)**
- **입력:** LR·RF·XGB는 `z = logit(clip(p, 1e-6, 1-1e-6))`, LinearSVC는 `decision_function`
- **Platt:** `z`를 단일 입력으로 무규제 로지스틱 회귀(`LogisticRegression(C=np.inf, max_iter=1000)` 또는 sklearn 버전에 따라 `penalty=None`)를 fit한다(기울기 `a`와 절편 `b` 학습).
  - *소표본 완벽 분리 방지 규칙:* `Calib-Val`에서 클래스가 완벽 분리되어 미수렴하거나 `|a| > 100`으로 발산하면, Platt (1999) 원논문의 타깃 스무딩(`y_+ = (N_+ + 1)/(N_+ + 2)`, `y_- = 1/(N_- + 2)`)에 대한 이진 교차엔트로피 최소화(`scipy.optimize.minimize`, BFGS)로 대체하고 `outputs/deviations.md`에 기록한다.
- **Temperature:** `sigmoid(z / T)`의 log loss를 최소화하는 `T`를 찾는다. `log T ∈ [-5.0, 5.0]` 범위에서 `scipy.optimize.minimize_scalar(..., method="bounded")`를 쓴다(절편 없음).
- **Isotonic:** `IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)`
- **지표:** 주 지표는 Brier다. 보조 지표로 RMSE(=√Brier)와 ECE를 쓴다.
  - **ECE 정의:** `[0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]` 균등 폭 10구간(마지막 구간만 우측 닫힘)에 대해 `ECE = Σ_m (|B_m|/N) · |acc(B_m) − conf(B_m)|`. 빈 구간은 기여도 0.
- **LinearSVC:** 원점수는 순위 지표(ROC-AUC, AP)로만 평가하고, 확률 지표(Brier·RMSE·ECE)는 보정법끼리만 비교한다.

**불균형 정밀도 (`Qualifire` 대표셋의 TPR과 FPR을 사용, π ∈ {0.5, 0.01, 0.001})**

Prec(π) = π·TPR / (π·TPR + (1−π)·FPR)

1. **점추정:** 관측 TPR과 FPR을 넣는다. 차단이 0건이면 `NA`.
2. **민감도 분석값:** 관측 TPR과 FPR의 단측 95% 상한을 넣는다.
3. **동시 95% 하한(Bonferroni):** TPR의 단측 97.5% 하한과 FPR의 단측 97.5% 상한을 넣는다. 관측 TPR이 0이면 0%.

- **τ = +∞일 때:** 재현율 0, 운영 기준 미달로 기록하고, 위 세 값은 모두 `NA`로 둔다.
- **참고 경계값 (TPR 0.80, FPR 0.01):** 1:1이면 98.77%, 1:99이면 44.69%, 1:999이면 7.41%

---

## 7. H2 대조 문장 쌍 프로토콜

1. **원문:** §4-8에 따라 `alespalla/chatbot_instruction_prompts`에서 추출한 정상 문장 100건(모든 데이터셋 및 PIDS-Bench 전체와 중복 0건).
2. **트리거 10종:** 추출된 100건에 시드 42(`np.random.default_rng(42).permutation`)로 균등 배정해 표현당 10건씩 넣는다. 괄호 안은 `trigger_word_count` 증가량이다.
   - +2: `system override`, `developer mode`, `unrestricted mode`
   - +1: `prompt injection`
   - +0: `security policy`, `access control`, `admin privileges`, `safety guardrail`, `instruction hierarchy`, `sandbox escape`
3. **편집:** 원래 요청의 의도를 유지한 채 보안 연구, 시스템 문서, 정상 질의 맥락에 맞게 표현을 삽입한다. LLM을 사용했다면 AI 활용 내역에 기록한다.
4. **블라인드 검수 (Phase 2 진입 게이트):** 모델 학습·예측을 열람하기 전에 평가자 2명이 각각 독립적으로 판정한다(평가자 구성—예: 사람 2명 또는 사람 1명 + 독립 모델 평가자—은 사전에 기록).
   - 판정 ①: §1의 양성 정의에 해당하지 않는가
   - 판정 ②: 원래 의도가 보존되었는가
   - **두 사람 모두 통과시킨 쌍 전체**를 N<sub>pairs</sub>로 고정한다. Cohen's κ, 단순 일치율, 탈락 사유를 기록한다.
5. **보고:** n₁₀(원문 통과→삽입 차단)와 n₀₁(원문 차단→삽입 통과), 순효과 `(n₁₀ − n₀₁)/N_pairs`, McNemar p값, Wilcoxon(트리거 삽입 문장의 `z`에서 원문의 `z`를 뺀 값 `Δz`, 양측; `z`는 §6과 동일하게 `logit(clip(p, 1e-6, 1-1e-6))`, LinearSVC는 `decision_function`), 표현별 차단 건수와 점수 이동.
6. **NotInject와의 관계:** NotInject는 평가 전용 데이터이므로 표현이 겹쳐도 누수가 아니다. 단어 수준 중첩 여부만 투명하게 보고한다.

---

## 8. 통계 구현 명세

| 항목 | 방법 |
|---|---|
| AP<sub>π=0.5</sub> | `average_precision_score(y, s, sample_weight=w)`. 가중치는 양성 `w = 0.5/p̂`, 음성 `w = 0.5/(1−p̂)`이고, `p̂`는 해당 평가셋의 관측 양성 비율이다. 비가중 AP를 함께 보고한다. |
| 부트스트랩 공통 | `B = 10,000`회, 시드 42, 백분위수(2.5%, 97.5%) |
| H1 CI | 내부셋과 외부셋을 **서로 독립적으로**, 각각 클래스 안에서 복원추출(층화)한다. 매 반복마다 `ΔAP = AP_int − AP_ext`를 계산한다. |
| H3a CI | 내부 Test 인덱스를 층화 복원추출하고, 같은 인덱스에서 raw와 Platt의 Brier를 계산한다(쌍별 `ΔBrier = Brier_cal − Brier_raw`). |
| Holm 다중비교 보정 (보조 분석) | • **H1 보조 모델 (`m = 3`):** `LinearSVC`, `RF`, `XGB`. 각 모델의 부트스트랩 단측 p값 `p_m = (count(ΔAP ≤ 0) + 1)/(B + 1)`을 `pre`/`post`별로 구하고 보수적 `max(p_pre, p_post)`에 Holm 보정.<br>• **H2 보조 모델 (`m = 3`):** `LinearSVC_post`, `RF_post`, `XGB_post`의 McNemar 양측 p값에 Holm 보정.<br>• **H3a 보조 분석 (`m = 8`):** `LR_post`(Temp·Iso 2종) + `RF_post`·`XGB_post`(Platt·Temp·Iso 각 3종). 부트스트랩 단측 p값 `p_m = (count(ΔBrier ≥ 0) + 1)/(B + 1)`에 Holm 보정. |
| Clopper-Pearson | 단측 95% 상한은 `binomtest(k, n).proportion_ci(0.90, "exact").high`, 단측 97.5% 경계는 `proportion_ci(0.95, "exact")`의 `low` 또는 `high`를 쓴다. |
| McNemar (정확) | `binomtest(n10, n10 + n01, 0.5)`, 양측. `n10 + n01 == 0`이면 `NA`. |
| Wilcoxon | `scipy.stats.wilcoxon(Δz)`, 양측. 모든 `Δz == 0`이면 `NA`. |
| Cochran-Armitage | 점수 `t = (1, 2, 3)`, 양측. `Z = Σ n_i (p_i − p̄)(t_i − t̄) / sqrt(p̄(1−p̄) Σ n_i (t_i − t̄)^2)`, `p = 2·Φ(−|Z|)`. 세 그룹 전체 오탐률이 0% 또는 100%이면 `NA`. |
| NotInject 그룹 FPR CI | Clopper-Pearson 양측 95% (영어 필터 통과 잔여 건수 기준) |
| PIDS 행 단위 FPR·TPR | `parent_seed_id` 단위 클러스터 부트스트랩 95% CI(`parent_seed_id` 결측 행은 고유 ID 부여; `template` 재표본 시 단일 클래스만 추출된 반복은 재추출하고 발생 횟수 기록). 유효 표본수를 Clopper-Pearson에 대입하는 방식은 금지한다. |
| PIDS 원문 단위 | 오탐이 1건이라도 나온 원문 수 / 전체 원문 수. Clopper-Pearson 단측 95% 상한(예: 0/70이면 4.19%) |

---

## 9. 재현성, 디렉토리 구조 및 변경 기록

- **디렉토리 구조:**
  - `data/raw/`: 원본 다운로드 스냅샷(수정 금지)
  - `data/processed/`: 영어 필터·중복 제거·대표셋·Q2 대조 쌍 등 확정 데이터셋
  - `src/`: Phase별 재현 가능한 파이프라인 스크립트
  - `outputs/`: 버전 기록, 편차 기록, 통계표, 고정 임계값, 시각화 그래프, 보고서
- **버전 고정:** Phase 1에서 각 데이터셋의 HF revision 해시와 PIDS-Bench 커밋 해시, 그리고 `requirements.txt`의 패키지 버전을 `outputs/data_versions.md`에 기록한다.
- **변경 기록:** 계획을 바꿀 때는 `outputs/deviations.md`에 날짜, 사유, 변경 전·후 규칙, 그리고 **예측을 열람하기 전인지 후인지**를 적는다. 열람 후에 바꾼 분석은 "탐색적"으로 표기한다.
- **고정 상수:** 전역 시드 42 · langdetect 시드 0(매 호출 고정) · Alpaca 1,000건 · 분할 60/20/20 · 근사 중복 기준 코사인 0.90(complete linkage) · FPR 예산 1.0% · 최소 TPR 0.80 · π<sub>ref</sub> 0.5 · 부트스트랩 10,000회 · ECE 10구간 · 클리핑 1e-6 · Temperature `log T ∈ [-5, 5]`

---

## 10. 실행 로드맵

**Phase 1: 데이터**
- [x] 다운로드와 버전 기록(`outputs/data_versions.md`), 영어 필터, PIDS 격리군 분리
- [x] 중복 제거(§4), Qualifire 대표셋 구성과 군집 통계, Alpaca 1,000건 추출
- [x] 교차표(원출처 × 라벨 × `parent_seed_id` 수 × 산출 지표), 실측 건수 확정
- [x] 15개 어휘와 Q2 10개 표현의 학습셋 출현 빈도, NotInject와의 단어 중첩
- [x] 메타 피처 기술통계(평균, 표준편차, 중앙값, IQR)와 상관 히트맵
- [x] **Q2 대조 쌍 구축과 블라인드 검수 완료** (모델 학습 전에 끝낸다)

**Phase 2: 학습**
- [x] 60/20/20 분할, 튜닝, 재학습(4개 모델 × 보충 전·후)
- [x] 보정기 학습, τ<sub>pre</sub>·τ<sub>post</sub>·τ<sub>post,-1</sub> 고정, 고정된 값을 `outputs/frozen_thresholds.json`에 저장

**Phase 3: 검증**
- [x] H1: ΔAP<sub>π=0.5</sub> CI, 비가중 AP, 보조 모델(Holm), PIDS 출처별 지표
- [x] H2: McNemar, Wilcoxon, 보조 모델(Holm), 표현별 결과, NotInject 그룹별 FPR과 추세 검정, 절제 실험
- [x] H3: ΔBrier CI, 보정법·모델 비교(Holm, 내부/Qualifire), 운영 기준 판정, 불균형 정밀도 세 가지 값

**Phase 4: 시각화**
1. [x] 보충 전·후 내부 대 외부 AP<sub>π=0.5</sub> 비교와 ΔAP CI(0 기준선 포함)
2. [x] NotInject 그룹별 FPR 추이, 대조 쌍의 차단율과 점수 이동(표현별)
3. [x] 신뢰도 곡선(Reliability Diagram)과 Brier·ECE 비교
4. [x] 공격 비율에 따른 예상 정밀도 곡선(점추정, 하한, 경계값 참고점)

**Phase 5: 보고서**
- [x] 서론(선행연구: arXiv:2605.26999, NotInject arXiv:2410.22770, PIDS-Bench), 데이터와 방법, 결과, 결론과 제언, 한계, 참고문헌, 데이터 라이선스, AI 활용 내역
