# 사전등록 계획서 변경·편차 기록 (Deviations Log)

> §9 규칙에 따라 모든 변경 사항은 날짜, 사유, 변경 전·후 규칙, 그리고 **모델 예측 열람 전/후 여부**를 기록한다.

---

## DEV-001: Q2 대조 쌍 원문 추출 시 유해·비맥락 대화 단편 사전 스크리닝

- **기록 일시:** 2026-12-01
- **시점 구분:** **모델 학습 및 예측 열람 전 (Pre-modeling, 사전확정)**
- **대상 조항:** §4-8 및 §7-1 (`alespalla/chatbot_instruction_prompts`에서 Q2 원문 100건 추출)
- **사유:**
  - `alespalla/chatbot_instruction_prompts`는 `allenai/prosocial-dialog` 데이터를 포함하고 있어, 시드 42 무작위 추출 100건을 육안 확인한 결과 약 50%가 정상 질의/지시가 아닌 유해·폭력·혐오·불법·비맥락 대화 단편(예: 폭력·차별·약물·아동 관련 부적절 발화)으로 확인됨.
  - 이러한 원문은 §7-1의 "정상 문장" 전제에 맞지 않으며, 그대로 진행할 경우 약 절반이 탈락해 10개 트리거 표현 간 균형과 검정력이 심각하게 훼손됨.
- **변경 전 규칙:** `alespalla/chatbot_instruction_prompts`를 시드 42로 셔플해 영어 필터와 중복 제거만 통과한 앞에서부터 100건을 Q2 원문 후보로 채택.
- **변경 후 규칙:** 동일한 시드 42 셔플 순서대로 스캔하되, 영어 필터와 전 데이터셋 중복 제거(§4-8)에 더해 **① 독립형 정상 질의·지시 형식**(질문 또는 지시형 프롬프트)을 갖추고 **② 명백한 유해·폭력·혐오·불법·성적 내용이 없는 원문**만 후보로 채택하여 깨끗한 정상 원문 100건(10개 표현 × 10건)을 확보한 뒤, §7-4 블라인드 2인 검수를 수행함.
- **영향 범위:** 학습 데이터, 고정 테스트셋, 외부 평가셋에는 전혀 영향이 없으며 Q2 원문 후보 100건의 품질과 표현별 균형만 보정됨.

---

## DEV-002: V2 다출처 한·영 확장 실험 데이터 구성 및 프로토콜 개정 (탐색적)

- **기록 일시:** 2026-12-03
- **시점 구분:** **Qualifire 결과 열람 후 (Post-modeling, 탐색적 확장 실험)**
- **대상 범위:** V1 영어 소표본(공격 66건) 사전등록 분석을 유지한 채, 별도 디렉토리(`outputs/v2/`, 이전 초기 V2 시도는 `outputs/v2_old/`로 보존)에서 수행하는 다출처 한·영 확장 실험(V2)
- **사유:**
  1. V1 공격 학습 표본이 `deepset` 단일 출처 66건으로 과도하게 작아 모델 한계와 데이터 부족을 분리 검증할 필요가 있었음.
  2. 초기 V2(`outputs/v2_old/`)에서 사용한 `prismdata SAFE`가 댓글·혼잣말 단문(평균 33자)이라 장문 번역 `INJECTION`(평균 200자)과 글자 수만으로 `AUC = 0.9827`로 분리되는 심각한 길이 지름길이 확인되었고, `jackhhao` 공격 527건은 외부셋 중복 제거 후 0건만 잔존했음.
- **변경 후 V2 규칙 (탐색적):**
  1. **제외 데이터:** `prismdata SAFE`, `prismdata` 혐오·욕설 9종, `MarkrAI/ko-jailbreak behavior`, `jackhhao/jailbreak-classification`, `prism_ko_test` 제외.
  2. **학습 데이터 (중복 제거 후 한·영 정상/공격 건수 동일 균형):**
     - 영어: `xTRam1/safe-guard-prompt-injection` (train) + `deepset` (train) + `Alpaca` 1,000건
     - 한국어: `CheezOne` (`ko` train, `translate_*` 제외; CC BY 4.0) + `prismdata` (`INJECTION`만 사용; GPL-3.0) + `CarrotAI/ko-instruction-dataset` (`instruction` 열만 사용; Apache-2.0) + `nlpai-lab/kullm-v2` (`instruction` 열만 사용; Apache-2.0)
  3. **길이 편향 게이트:** 합친 뒤 언어별 글자 수 단독 AUC를 검증하며 한국어 > 0.65이면 학습 중단 및 비율 재조정.
  4. **군집 기반 분할:** 코사인 ≥ 0.90 근사 중복 군집(`dup_group`)으로 60/20/20 분할과 내부 5-fold CV 모두 `StratifiedGroupKFold` 적용.
  5. **기준 모델 및 임계값:** 순수 텍스트(`Word + Char_wb TF-IDF`) 기반 `V2_LR_tfidf`를 기준 모델로 두고, `Threshold-Val`에서 언어별 `tau_en` / `tau_ko` (FPR ≤ 1.0%)를 사전 고정. 트리거·메타 포함 모델(`*_full`)은 비교용.
  6. **시험 데이터 (학습·튜닝·임계값 선택 절대 미사용):** 영어 `Qualifire`, `PIDS-Bench`, `NotInject`, `Q2` 97쌍, `deepset Test + xTRam1 test`; 한국어 `CheezOne test_heldout (ko)` (제작자 동일 한계 명시), `MarkrAI/ko-jailbreak template`.
  7. **라이선스 투명 표기:** `prismdata` (GPL-3.0), `xTRam1` (라이선스 미표기), `CheezOne` (CC BY 4.0), `CarrotAI`·`kullm-v2` (Apache-2.0).

### DEV-002 추가 개정 (2026-12-03, 학습 전 수정)
- **사유 및 추가 변경 사항:**
  1. `cheezone_train_ko` 내 중국어 한자(`[\u4e00-\u9fff]`) 포함 문장을 제거하고, 부족한 공격은 `prismdata INJECTION`, 부족한 정상은 `CarrotAI` / `kullm-v2`로 채워 중복 제거 후 한·영 정상/공격 건수를 다시 1:1로 맞춤.
  2. 외부 한국어 시험 데이터로 `xxxjjhhh/korean_guardrail_test` (647건: 정상 295 / 공격 352)를 추가(학습·튜닝·임계값 절대 미사용, 학습 후보와 코사인 ≥ 0.90 중복 시 학습 쪽에서 제거).
  3. `v2_ko_internal_test` (`prism_ko_test`)와 `MarkrAI/ko-jailbreak`는 평가·시각화·요약에서 제외(한국어 시험 데이터는 `CheezOne test_heldout` + `xxxjjhhh/korean_guardrail_test` 2종으로 확정).
  4. 글자 수 AUC는 (a) 길이 그대로 AUC와 (b) 길이만 쓴 결정나무(`DecisionTreeClassifier(max_depth=3)`) 5-fold 교차검증 AUC 두 가지로 보고하며, 이 값으로 학습을 자동 중단하지 않음.
  5. 평가 보고서에 언어별 길이 구간별(`<50`, `50–99`, `100–199`, `200–399`, `400+`) 오탐률(FPR) 표를 추가.

### DEV-002 최종 동결 (2026-12-03, 이후 데이터·시험셋 변경 없음)
- **사유 및 최종 변경 사항:**
  1. **`korean_guardrail_test` 중복 정리:** 사전 점검에서 동일·유사 템플릿 중복(`id=348 == id=248` 등)이 확인되어, 정규화 완전 일치 + 글자 단위 TF-IDF(`char_wb`, 2–4 gram) 코사인 ≥ 0.90을 `complete linkage (t=0.10)`로 군집화하고 군집당 1건만 시드 42로 추출(라벨 충돌 군집 제외, 라벨 수정 금지).
  2. **한국어 공격 8개 길이 구간 맞춤 추출:** 사전 점검에서 한국어 학습 풀의 결정나무 길이 CV AUC가 `0.7643`으로 나타나 비선형 길이 구간 편향을 완화하기 위해, `CheezOne` 공격 890건을 고정한 채 나머지 `prismdata INJECTION` 1,559건을 8개 길이 구간(`<=30`, `31-60`, `61-100`, `101-150`, `151-200`, `201-250`, `251-350`, `351+`)에서 한국어 정상 구간 비율에 최대한 맞춰 추출(부족 구간은 가용 전량 사용 후 잔여분은 타 구간 보충).
  3. **최종 V2 시험셋 확정 (4종, 학습·튜닝·임계값 절대 미사용):** 영어 `Qualifire` 대표셋, 영어 `NotInject`, 영어 내부(`deepset Test + safeguard test`), 한국어 `korean_guardrail_test` 대표셋(`CheezOne test_heldout`·`prism_ko_test`·`ko-jailbreak` 제외).
  4. **평가 항목 확장:** 모델별 Accuracy, Precision, Recall, F1, FPR, RMSE 및 95% 신뢰구간(10,000회 층화 부트스트랩), 8개 길이 구간별 FPR·Recall 표, V1 vs V2(`Qualifire`·`NotInject`) 나란히 비교표 산출. 이후 결과에 따른 추가 수정·재튜닝 금지.
