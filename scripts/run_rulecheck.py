"""규칙 기반 일관성 검사 평가(OCR 총액 vs 품목 합계).
1단계: PREP=1 python scripts/run_rulecheck.py     → data/manifest/items.jsonl (정답 품목에서 기대 총액을 만든다)
2단계: SCENS=original,low_0.5 OUT=results_rule_a CUDA_VISIBLE_DEVICES=0 python scripts/run_rulecheck.py
(시나리오를 나눠 GPU별로 병렬 실행한 뒤 rule_check.csv를 합친다)
"""
import os
import sys

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'src')]
manifest = 'data/manifest/receipts.jsonl'
items = 'data/manifest/items.jsonl'

from receiptguard.degrade import SCENARIOS
from receiptguard.rulecheck import (build_items, evaluate_rule_check, evaluate_rule_check_multi,
                                    evaluate_rule_check_ocr_items, evaluate_rule_check_verify)
from receiptguard.detected import evaluate_rule_check_detected

if os.environ.get('PREP') == '1':
    print('기대 총액을 만든 영수증(일치/전체):', build_items(manifest, 'data/korie_ie', items), flush=True)
else:
    scens = os.environ.get('SCENS', ','.join(SCENARIOS)).split(',')
    out = os.environ.get('OUT', 'results_rule')
    fn = (evaluate_rule_check_detected if os.environ.get('DETECTED') == '1'
          else evaluate_rule_check_ocr_items if os.environ.get('OCRITEMS') == '1'
          else evaluate_rule_check_verify if os.environ.get('VERIFY') == '1'
          else evaluate_rule_check_multi if os.environ.get('MULTI') == '1' else evaluate_rule_check)
    kw = {}
    if os.environ.get('VARIANTS') == '15' and fn is evaluate_rule_check_verify:
        from receiptguard.ocr import VARIANTS_15
        kw['variants'] = VARIANTS_15
    df = fn(manifest, items, scens, out, split=os.environ.get('SPLIT', 'test'), engine=os.environ.get('ENGINE', 'easyocr'), **kw)
    print(df.round(3).to_string(), flush=True)
    print('완료', flush=True)
