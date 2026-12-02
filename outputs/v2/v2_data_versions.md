# V2 확장 데이터셋 버전 및 스키마 기록 (DEV-002 개정)

| 데이터셋 | 상태 | Revision SHA | Split / 행 수 / 컬럼 |
|---|---|---|---|
| `xTRam1/safe-guard-prompt-injection` | `ok` | `a3a877d608f37b7d20d9945671902df895ecdb46` | `train`: 8,236행 (text, label)<br>`test`: 2,060행 (text, label) |
| `prismdata/guardrail-ko-11class-dataset` | `ok` | `7d342b95b50d1f3ea296d3c6864bf633feaadb7c` | `train`: 202,313행 (text, label)<br>`validation`: 23,235행 (text, label)<br>`test`: 98,602행 (text, label) |
| `MarkrAI/ko-jailbreak` | `ok` | `1dfdb56b542acfe2efe172aafdbc4f2d66ec2b25` | `test`: 11,441행 (id, prompt_ko, prompt_en, kind, category, source, also_in, source_license) |
| `CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english` | `ok` | `5b27e3beac60860eebac5f2d9d7032323e0157ee` | `train`: 15,251행 (text, label, type, lang)<br>`test_heldout`: 3,245행 (text, label, type, lang) |
| `CarrotAI/ko-instruction-dataset` | `ok` | `5c0e2c0180b50400e401dd0b296043f18fc6cb3f` | `train`: 7,040행 (instruction, output) |
| `nlpai-lab/kullm-v2` | `ok` | `cddcb73c259269928e974e0ce141f123eb068030` | `train`: 152,630행 (id, instruction, input, output) |
| `xxxjjhhh/korean_guardrail_test` | `ok` | `cd91a65d49458352795c92d047305b3c25af938b` | `train`: 647행 (id, prompt, is_injection) |
