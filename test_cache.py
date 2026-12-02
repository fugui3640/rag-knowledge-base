# -*- coding: utf-8 -*-
"""缓存验收测试（不调用 DeepSeek，只测检索层缓存）。"""
import io, sys, time, shutil, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))

import retrieval_cache
from cached_retrieval import retrieve_cached
from two_stage_retrieval import retrieve_two_stage

Q = '学习 Python 基础时，需要掌握哪些核心知识？'

def show(label, results, meta, expect):
    ids = [r['index'] for r in results]
    ok = '命中' if meta['cache_hit'] else '未命中'
    print('  %-22s 缓存=%-6s 检索耗时=%7.2fms  前5片段=%s' % (label, ok, meta['retrieval_ms'], ids))
    return meta['cache_hit']

print('预热模型（不计入测试）')
retrieve_two_stage('预热', top_k=1, recall_n=1)
retrieval_cache.clear()
print()

# 测试 1：第一次提问
print('测试 1：第一次提问 → 预期未命中')
r1, m1 = retrieve_cached(Q, 5, 15)
hit1 = show('第一次', r1, m1, False)
assert hit1 is False, '第一次不应命中'
print('  PASS')
print()

# 测试 2：相同问题第二次提问
print('测试 2：相同问题第二次 → 预期命中，耗时明显下降')
r2, m2 = retrieve_cached(Q, 5, 15)
hit2 = show('第二次', r2, m2, True)
assert hit2 is True, '第二次应命中'
assert [r['index'] for r in r1] == [r['index'] for r in r2], '缓存结果与首次不一致'
speedup = m1['retrieval_ms'] / max(m2['retrieval_ms'], 0.01)
print('  加速比：%.1fx' % speedup)
assert speedup > 50, '加速不明显'
print('  PASS')
print()

# 测试 3：更换问题
print('测试 3：更换问题 → 预期未命中')
r3, m3 = retrieve_cached('如果每天学习 4 到 6 小时，应该如何安排学习时间？', 5, 15)
assert show('换问题', r3, m3, False) is False
print('  PASS')
print()

# 测试 4：修改知识库内容 → 缓存失效
print('测试 4：修改知识库内容 → 预期缓存失效')
target = r'uploads\\新建 文本文档.txt'
backup = r'_tmp_backup_doc.txt'
shutil.copyfile(target, backup)
try:
    with open(target, 'a', encoding='utf-8') as f:
        f.write('\\n\\n（缓存测试临时追加内容）')
    r4, m4 = retrieve_cached(Q, 5, 15)
    hit4 = show('改内容后', r4, m4, False)
    assert hit4 is False, '知识库变化后不应命中'
    print('  PASS')
finally:
    shutil.copyfile(backup, target)
    os.remove(backup)
print('  已恢复文档原文')
print()

# 测试 5：修改检索配置 → 缓存失效
print('测试 5：修改检索配置 → 预期缓存失效')
retrieval_cache.clear()
retrieve_cached(Q, 5, 15)  # 先填充
old_model = retrieval_cache.RETRIEVAL_CONFIG['reranker_model']
try:
    retrieval_cache.RETRIEVAL_CONFIG['reranker_model'] = 'BAAI/bge-reranker-v2-m3'
    r5, m5 = retrieve_cached(Q, 5, 15)
    show('改配置后', r5, m5, False)
    assert m5['cache_hit'] is False, '检索配置变化后不应命中'
    print('  PASS')
finally:
    retrieval_cache.RETRIEVAL_CONFIG['reranker_model'] = old_model
print()

# 测试 6：修改调用参数 → 缓存失效
print('测试 6：改 top_k → 预期缓存失效')
retrieval_cache.clear()
retrieve_cached(Q, 5, 15)
_, m6 = retrieve_cached(Q, 3, 15)
print('  top_k 从 5 改成 3：cache_hit =', m6['cache_hit'])
assert m6['cache_hit'] is False, '调用参数变化后不应命中'
print('  PASS')
print()

print('缓存统计：', retrieval_cache.stats())
print('全部通过')