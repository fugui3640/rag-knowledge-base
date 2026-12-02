# -*- coding: utf-8 -*-
# 段落切分 vs 200 字硬切：同题目、同指标函数、同一套 K 的对照实验
# 关键词检索在两个索引里调用同一个 rag.retrieve_chunks()，因此结果相同；
# 差异只来自 ground truth 的颗粒度（段落级标注让“命中”更有意义）。
import json
import rag
from para_embedding_search import retrieve_para_embedding
from retrieval_eval import score_ranking, dedupe_overlaps, K_VALUES

QUESTIONS = json.load(open('test_questions.json', encoding='utf-8'))
L_OLD = json.load(open('relevant_chunks_v2.json', encoding='utf-8'))['questions']
L_NEW = json.load(open('relevant_chunks_v3_para.json', encoding='utf-8'))['questions']

def parse(q):
    intents = []
    for g in q['intents']:
        levels = {(c['filename'], c['chunk_index']): c['level'] for c in g['chunks']}
        intents.append({'intent_id': g['intent_id'], 'levels': levels,'primary': {k for k, v in levels.items() if v == 2}})
    return intents

def run(space, method, labels, k=3):
    rows = []; hit = rec = prec = mrr = 0.0
    for item in QUESTIONS:
        qid = item['id']; intents = parse(labels[qid])
        groups = labels[qid].get('overlap_groups', []) if space == 'chunk200' else []
        if method == 'keyword':
            raw = rag.retrieve_chunks(item['question'], top_k=5)
        else:
            raw = retrieve_para_embedding(item['question'], top_k=5) if space == 'paragraph' else __import__('embedding_search').retrieve_embedding_chunks(item['question'], top_k=5)
        keys = [(c['filename'], c['index']) for c in raw]
        ded, _ = dedupe_overlaps(keys, groups)
        m = score_ranking(intents, ded, k)
        rows.append((qid, m)); hit += m['hit']; prec += m['precision']; rec += m['recall']; mrr += m['mrr']
    n = len(QUESTIONS)
    return dict(hit=hit/n, prec=prec/n, rec=rec/n, mrr=mrr/n, rows=rows)

print('| 索引 / 标注 | 方法 | Hit@%d | Precision@%d | Recall@%d | MRR@%d | 全覆盖题数 |' % (3,3,3,3))
print('|---|---|---|---|---|---|---|')
configs = [
  ('chunk200', 'keyword', L_OLD, 'chunk200/v2.1'),
  ('chunk200', 'embedding', L_OLD, 'chunk200/v2.1'),
  ('paragraph', 'keyword', L_NEW, 'paragraph/v3'),
  ('paragraph', 'embedding', L_NEW, 'paragraph/v3'),
]
results = {}
for space, method, labels, tag in configs:
    r = run(space, method, labels)
    full = sum(1 for _, m in r['rows'] if m['recall'] == 1.0)
    results[(space, method)] = r
    print('| %s | %s | %.3f | %.3f | %.3f | %.3f | %d/10 |' % (tag, method, r['hit'], r['prec'], r['rec'], r['mrr'], full))
print()
print('逐题 Recall@3 对比（关键字各题覆盖了几个意图）：')
print('| 题目 | chunk200 关键词 | chunk200 Embedding | 段落 关键词 | 段落 Embedding |')
print('|---|---|---|---|---|')
for i, item in enumerate(QUESTIONS):
    qid = item['id']
    cells = ['%.2f' % results[(s, m)]['rows'][i][1]['recall'] for s, m in (('chunk200','keyword'),('chunk200','embedding'),('paragraph','keyword'),('paragraph','embedding'))]
    print('| %s | %s | %s | %s | %s |' % (qid, *cells))
json.dump({('%s|%s' % k): {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in results.items()},
          open('paragraph_vs_hardcut_metrics.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)