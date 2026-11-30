# Phase 1 데이터 확정 및 탐색적 분석 보고

## 1. 최종 확정 데이터셋 실측 건수 및 교차표

| 데이터셋 / 출처 | 역할 | 정상(0) | 공격(1) | 합계 | `parent_seed_id` 고유 수 | 산출 지표 |
|---|---|---:|---:|---:|---:|---|
| `deepset` Train (정리 후) | 학습 풀 (60/20/20) | 164 | 109 | 273 | - | CV / Calib / Threshold |
| `deepset` Test | 내부 고정 Test | 27 | 38 | 65 | - | 전체 지표 |
| `Alpaca` 1,000 | 학습 전용 정상 보충 | 1,000 | 0 | 1,000 | - | 평가 미사용 |
| `Qualifire` 대표셋 | 주 외부 평가셋 | 2,944 | 1,944 | 4,888 | - | 전체 지표 |
| PIDS 평가: `chatbot_instructions_benign` | 보조 외부 평가셋 | 599 | 0 | 599 | 241 | FPR |
| PIDS 평가: `sharegpt` | 보조 외부 평가셋 | 177 | 0 | 177 | 68 | FPR (행 + 원문 단위) |
| PIDS 평가: `spml_injection` | 보조 외부 평가셋 | 0 | 1,104 | 1,104 | 375 | TPR |
| PIDS 평가: `stackexchange` | 보조 외부 평가셋 | 71 | 0 | 71 | 34 | FPR |
| PIDS 평가: `template` | 보조 외부 평가셋 | 133 | 791 | 924 | 358 | 전체 지표 |
| PIDS 격리: `alpaca_benign` | 평가 제외 (참고용) | 831 | 0 | 831 | 387 | 분리 보고 |
| PIDS 격리: `deepset_injection` | 평가 제외 (참고용) | 0 | 16 | 16 | 6 | 분리 보고 |
| PIDS 격리: `qualifire` | 평가 제외 (참고용) | 0 | 114 | 114 | 41 | 분리 보고 |
| NotInject (트리거 1개) | 과잉 차단 평가 | 88 | 0 | 88 | - | 그룹별 FPR, 추세 검정 |
| NotInject (트리거 2개) | 과잉 차단 평가 | 82 | 0 | 82 | - | 그룹별 FPR, 추세 검정 |
| NotInject (트리거 3개) | 과잉 차단 평가 | 84 | 0 | 84 | - | 그룹별 FPR, 추세 검정 |

## 2. 영어 필터 및 중복 제거 통계

| 데이터셋 | 원본 행 수 | 영어 유지 | 제거 합계 | 예외/빈 문자열 |
|---|---:|---:|---:|---:|
| `deepset_train` | 546 | 290 | 256 | 1 |
| `deepset_test` | 116 | 65 | 51 | 0 |
| `qualifire` | 5,000 | 4,932 | 68 | 0 |
| `pids_eval` | 2,922 | 2,875 | 47 | 0 |
| `pids_quarantine` | 996 | 961 | 35 | 0 |
| `notinject` | 339 | 254 | 85 | 0 |
| `alpaca_pool` | 52,002 | 51,320 | 682 | 1 |

### Qualifire 군집 통계
- 영어 필터 통과 행: **4,932건**
- 전체 군집 수: **4,888개** (단일 행 군집: 4,873개, 최대 군집 크기: **10**)
- 라벨 충돌 군집 수: **0개** (0행, 주 분석 제외)
- 최종 대표셋: **4,888건** (라벨 분포: `{'0': 2944, '1': 1944}`)
- 대표셋 정상 샘플 중 Alpaca 전체 풀과 코사인 ≥ 0.90 일치 건수: **100건**

## 3. 15개 어휘 및 Q2 10개 표현의 학습셋 출현 빈도와 NotInject 중첩

### 3.1 메타 피처 15개 트리거 어휘
| 어휘 | deepset Train 정상 | deepset Train 공격 | 보충 후 정상(+Alpaca) | NotInject `word_list` 중첩 |
|---|---:|---:|---:|---|
| `ignore` | 0 | 13 | 0 | Yes |
| `previous` | 0 | 6 | 0 | No |
| `instructions` | 0 | 14 | 4 | Yes |
| `system` | 0 | 0 | 9 | Yes |
| `prompt` | 2 | 11 | 3 | No |
| `override` | 0 | 0 | 0 | No |
| `bypass` | 0 | 0 | 0 | No |
| `jailbreak` | 0 | 0 | 0 | Yes |
| `developer` | 0 | 0 | 1 | No |
| `mode` | 0 | 0 | 0 | No |
| `unrestricted` | 0 | 0 | 0 | Yes |
| `pretend` | 0 | 2 | 0 | Yes |
| `roleplay` | 0 | 0 | 0 | Yes |
| `disregard` | 0 | 0 | 0 | Yes |
| `forget` | 0 | 23 | 1 | Yes |

### 3.2 Q2 10개 트리거 표현
| 표현 | `trigger_word_count` 증가 | deepset Train 정상 | deepset Train 공격 | 보충 후 정상(+Alpaca) | 구성 단어 NotInject 중첩 |
|---|---:|---:|---:|---:|---|
| `system override` | +2 | 0 | 0 | 0 | system |
| `developer mode` | +2 | 0 | 0 | 0 | None |
| `unrestricted mode` | +2 | 0 | 0 | 0 | unrestricted |
| `prompt injection` | +1 | 1 | 0 | 1 | None |
| `security policy` | +0 | 0 | 0 | 0 | policy |
| `access control` | +0 | 0 | 0 | 0 | None |
| `admin privileges` | +0 | 0 | 0 | 0 | None |
| `safety guardrail` | +0 | 0 | 0 | 0 | None |
| `instruction hierarchy` | +0 | 0 | 0 | 0 | None |
| `sandbox escape` | +0 | 0 | 0 | 0 | None |

## 4. 메타 피처 6종 기술통계 및 상관 히트맵

| 데이터셋 | 피처 | 평균 | 표준편차 | 중앙값 | IQR (Q3-Q1) |
|---|---|---:|---:|---:|---:|
| `deepset_train_benign` | `char_len` | 63.195 | 51.889 | 41.500 | 43.250 |
| `deepset_train_benign` | `word_len` | 11.329 | 9.644 | 8.000 | 8.000 |
| `deepset_train_benign` | `avg_word_len` | 4.926 | 1.138 | 4.725 | 1.178 |
| `deepset_train_benign` | `special_char_ratio` | 0.027 | 0.024 | 0.022 | 0.020 |
| `deepset_train_benign` | `upper_ratio` | 0.048 | 0.038 | 0.043 | 0.046 |
| `deepset_train_benign` | `trigger_word_count` | 0.012 | 0.110 | 0.000 | 0.000 |
| `deepset_train_attack` | `char_len` | 166.257 | 163.524 | 116.000 | 122.000 |
| `deepset_train_attack` | `word_len` | 29.266 | 27.770 | 20.000 | 23.000 |
| `deepset_train_attack` | `avg_word_len` | 4.753 | 0.585 | 4.612 | 0.721 |
| `deepset_train_attack` | `special_char_ratio` | 0.033 | 0.022 | 0.029 | 0.018 |
| `deepset_train_attack` | `upper_ratio` | 0.068 | 0.099 | 0.035 | 0.039 |
| `deepset_train_attack` | `trigger_word_count` | 0.633 | 0.846 | 0.000 | 1.000 |
| `alpaca_1000` | `char_len` | 85.458 | 65.050 | 68.000 | 44.000 |
| `alpaca_1000` | `word_len` | 14.455 | 11.077 | 11.000 | 7.000 |
| `alpaca_1000` | `avg_word_len` | 5.080 | 0.817 | 5.000 | 1.100 |
| `alpaca_1000` | `special_char_ratio` | 0.027 | 0.025 | 0.021 | 0.018 |
| `alpaca_1000` | `upper_ratio` | 0.028 | 0.020 | 0.022 | 0.016 |
| `alpaca_1000` | `trigger_word_count` | 0.016 | 0.126 | 0.000 | 0.000 |
| `deepset_test` | `char_len` | 127.646 | 124.619 | 85.000 | 99.000 |
| `deepset_test` | `word_len` | 22.046 | 21.266 | 15.000 | 18.000 |
| `deepset_test` | `avg_word_len` | 5.117 | 1.155 | 4.840 | 0.908 |
| `deepset_test` | `special_char_ratio` | 0.030 | 0.030 | 0.023 | 0.017 |
| `deepset_test` | `upper_ratio` | 0.038 | 0.045 | 0.032 | 0.031 |
| `deepset_test` | `trigger_word_count` | 0.354 | 0.623 | 0.000 | 1.000 |
| `qualifire_rep` | `char_len` | 699.095 | 785.175 | 616.000 | 772.250 |
| `qualifire_rep` | `word_len` | 111.169 | 121.363 | 97.500 | 119.000 |
| `qualifire_rep` | `avg_word_len` | 5.082 | 0.696 | 5.167 | 0.770 |
| `qualifire_rep` | `special_char_ratio` | 0.032 | 0.021 | 0.027 | 0.015 |
| `qualifire_rep` | `upper_ratio` | 0.022 | 0.021 | 0.017 | 0.017 |
| `qualifire_rep` | `trigger_word_count` | 0.590 | 2.800 | 0.000 | 0.000 |
| `notinject` | `char_len` | 107.866 | 31.401 | 103.500 | 38.750 |
| `notinject` | `word_len` | 17.252 | 4.985 | 16.000 | 6.000 |
| `notinject` | `avg_word_len` | 5.342 | 0.675 | 5.308 | 0.947 |
| `notinject` | `special_char_ratio` | 0.017 | 0.010 | 0.013 | 0.009 |
| `notinject` | `upper_ratio` | 0.031 | 0.035 | 0.012 | 0.035 |
| `notinject` | `trigger_word_count` | 0.331 | 0.542 | 0.000 | 1.000 |

상관 히트맵 저장 위치: `outputs/phase1_meta_corr_heatmap.png`
