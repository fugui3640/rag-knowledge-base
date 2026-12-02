# -*- coding: utf-8 -*-
# 证据口径 2x2 评测（最终可比版）
#   切分：200 字硬切 / 段落
#   检索：关键词 / 向量
# 每个检索结果先映射到“证据 ID”，再与同一套证据标注比较。
# 硬切片段无法可靠映射时标 pending：不参与命中、不计入分母，单独报告。
import io, sys, json, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import rag, embedding_search
from para_embedding_search import retrieve_para_embedding
from para_keyword_search import retrieve_para_keyword

E = json.load(open('evidence_units.json', encoding='utf-8'))
LAB = json.load(open('_evlabels.json', encoding='utf-8'))
HC = json.load(open('hardcut_to_evidence.json', encoding='utf-8'))
K = 3

def norm(s): return re.sub(r'\s+', '', s)
text_to_ev = {}
for k, v in E.items():
    if 'duplicate_of' not in v:
        text_to_ev.setdefault(norm(v['text']), []).append(k)
para_meta = json.load(open('vector_metadata_para.json', encoding='utf-8'))
para_ev = {}
for c in para_meta:
    body = c['text']
    if body.startswith(chr(0x300A)): body = body.split(chr(0x300B), 1)[1]
    ids = text_to_ev.get(norm(body), [])
    para_ev[(c['filename'], c['index'])] = ids[0] if ids else None

def intents_of(qid):
    by = {}
    for eid, info in LAB[qid].items():
        by.setdefault(info['intent'], {})[eid] = info['level']
    return [{'primary': {k for k, v in d.items() if v == 2}, 'levels': d} for d in by.values()]

def to_evidence(space, method, q):
    if method == 'keyword':
        raw = rag.retrieve_chunks(q, top_k=5) if space == 'hardcut' else retrieve_para_keyword(q, top_k=5)
    else:
        raw = embedding_search.retrieve_embedding_chunks(q, top_k=5) if space == 'hardcut' else retrieve_para_embedding(q, top_k=5)
    evs, pend = [], 0
    for r in raw:
        if space == 'paragraph':
            eid = para_ev.get((r['filename'], r['index']))
            if eid and eid not in evs:
                evs.append(eid)
            elif not eid:
                pend += 1
            continue
        m = HC.get('%s#%d' % (r['filename'], r['index']), {})
        st = m.get('status')
        if st in ('exact', 'covered') or (st == 'covered_at_least_half' and m.get('coverage', 0) >= 0.5):
            for e in m['evidence']:
                if e not in evs: evs.append(e)
        else:
            pend += 1
    return evs, pend

def score(qid, evs):
    intents = intents_of(qid)
    l2 = {e for it in intents for e in it['primary']}
    top = evs[:K]
    hit = 1 if any(e in l2 for e in top) else 0
    prec = sum(1 for e in top if e in l2) / K
    rec = sum(1 for it in intents if any(e in it['primary'] for e in top)) / len(intents)
    mrr = next((1 / i for i, e in enumerate(top, 1) if e in l2), 0.0)
    return hit, prec, rec, mrr

qs = json.load(open('test_questions.json', encoding='utf-8'))
table = {}
print('| 切分 | 检索 | Hit@3 | Precision@3 | Recall@3 | MRR@3 | 待处理 | 逐题 Recall@3 |')
print('|---|---|---|---|---|---|---|---|')
for space, slabel in (('hardcut', '200 字硬切'), ('paragraph', '段落切分')):
    for method, mlabel in (('keyword', '关键词'), ('embedding', '向量')):
        agg = [0.0] * 4; pend_total = 0; rows = []
        for item in qs:
            evs, pend = to_evidence(space, method, item['question'])
            pend_total += pend
            m = score(item['id'], evs)
            for i in range(4): agg[i] += m[i]
            rows.append((item['id'], round(m[2], 2)))
        n = len(qs)
        table['%s|%s' % (space, method)] = {'agg': [round(a / n, 4) for a in agg], 'rows': rows, 'pending': pend_total}
        print('| %s | %s | %.3f | %.3f | %.3f | %.3f | %d | %s |' % (slabel, mlabel, agg[0]/n, agg[1]/n, agg[2]/n, agg[3]/n, pend_total, ' '.join('%s:%s' % r for r in rows)))
json.dump(table, open('evidence_level_metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)