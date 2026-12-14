"""이름→무엇 순서 검사: reviewed morphemes, variable boundary, bounded transition gap."""
import json
import math
from pathlib import Path

import numpy as np

MIN_PHASE = 4       # 32개 정규화 샘플 중 각 동작에 최소 4개 필요
MAX_TRANSITION = 6  # 두 동작 사이 전환은 최대 6개 샘플까지 허용
MAX_PART_RATIO = 2.5
MIN_ORDER_MARGIN = .30  # 정순 비용이 역순보다 최소 30% 낮아야 함; 보류를 넓게 잡은 임시 기준
MIN_PART_MARGIN = .05


class PhraseOrder:
    def __init__(self, templates, rd):
        self.rd = rd
        self.templates = []
        for template in templates:
            if template['word'] != 'what_name':
                continue
            path = rd.REF_ROOT/'kr_what_name'/(template['name']+'.json')
            if not path.is_file():
                continue
            record = rd.ew.read_record(path)
            source = Path(record['source'])
            path = rd.ROOT/'data/morpheme'/Path(*source.parts[2:]).with_name(source.name+'_morpheme.json')
            annotation = json.loads(path.read_text(encoding='utf-8-sig'))
            reviewed = rd.ew.annotated_reference_range(record)
            fps = record.get('fps') or (max(f['frame'] for f in record['frames'])+1)/annotation['metaData']['duration']
            parts = []
            ranges = []
            for item in annotation['data']:
                bounds = (max(reviewed[0], math.ceil(item['start']*fps)),
                          min(reviewed[1], math.floor(item['end']*fps)))
                ranges.append(bounds)
                parts.append(rd.sequence(record,bounds))
            if len(parts) != 2:
                raise ValueError('이름/무엇 2개 구간이 필요합니다.')
            self.templates.append({**template, 'parts': parts, 'part_ranges': ranges})
        self._spreads = {}

    def check(self, seq, weights, exclude=None):
        rd = self.rd
        templates = [t for t in self.templates if not exclude or not exclude(t)]
        if len(templates) < 2:
            return {'passed': False, 'reason': 'phrase_order_unavailable'}
        key = (tuple(t['name'] for t in templates),tuple(sorted(weights.items())))
        if key not in self._spreads:
            self._spreads[key] = [max(.05,float(np.median([
                rd.dtw(rd.frame_costs(a['parts'][part],b['parts'][part],weights))
                for i,a in enumerate(templates) for b in templates[i+1:]]))) for part in (0,1)]
        spread = self._spreads[key]
        matrices = [[rd.frame_costs(t['parts'][part],seq,weights) for t in templates] for part in (0,1)]
        def distances(start,end):
            indices = np.round(np.linspace(start,end-1,rd.L)).astype(int)
            return [min(rd.dtw(m[:,indices]) for m in matrices[part])/spread[part] for part in (0,1)]
        prefix = {end:distances(0,end) for end in range(MIN_PHASE,rd.L-MIN_PHASE+1)}
        suffix = {start:distances(start,rd.L) for start in range(MIN_PHASE,rd.L-MIN_PHASE+1)}
        candidates = []
        for end,first in prefix.items():
            for start in range(end,min(end+MAX_TRANSITION,rd.L-MIN_PHASE)+1):
                second=suffix[start]
                candidates.append((end,start,first,second))
        forward = min(candidates,key=lambda c:(c[2][0]+c[3][1])/2)
        reverse = min((c[2][1]+c[3][0])/2 for c in candidates)
        end,start,first,second = forward
        score=(first[0]+second[1])/2
        margin=(reverse-score)/max(reverse,1e-9)
        part_margins=[(first[1]-first[0])/max(first[1],1e-9),
                      (second[0]-second[1])/max(second[0],1e-9)]
        good = (margin >= MIN_ORDER_MARGIN and max(first[0],second[1]) <= MAX_PART_RATIO
                and min(part_margins) >= MIN_PART_MARGIN)
        reason = None if good else ('phrase_order_reverse' if margin < 0 else 'phrase_order_uncertain')
        return {'passed': bool(good), 'reason': reason, 'forward_score':float(score),
                'reverse_score':float(reverse), 'margin':float(margin),
                'part_ratios':[float(first[0]),float(second[1])],
                'part_margins':list(map(float,part_margins)),
                'name_end_sample':end-1,'what_start_sample':start,
                'reference_ranges':{t['name']:t['part_ranges'] for t in templates}}
