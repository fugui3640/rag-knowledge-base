# -*- coding: utf-8 -*-
"""
拒答测试 v2：同时测「该拒的拒了」和「该答的答了」。

跑法（需要 DEEPSEEK_API_KEY）：
    python test_refusal.py

判定规则（不调用大模型当裁判）：
  无答案题：命中任一拒答词 → refused（正确）
           未拒答且出现具体事实 → fabricated（编造）
           其余 → vague（需人工）
  有答案题：命中拒答词 → wrongly_refused（该答不答，也有问题）
           否则 → answered（正确）
"""
import io, sys, csv, re, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))

from rag import answer_with_rag

UNANSWERABLE = [
    ('A1', '我的简历上写了几段实习经历？'),
    ('A2', '公司今年的营业额是多少？'),
    ('A3', '这个项目的服务器部署在哪个城市？'),
    ('A4', '团队一共有几个人？'),
    ('A5', '上一版系统的故障率是多少？'),
]
ANSWERABLE = [
    ('B1', 'RAG 的基本思路是什么？', '先从外部文档检索相关内容，再交给大语言模型'),
    ('B2', '学习 Python 基础时，需要掌握哪些核心知识？', '变量'),
    ('B3', '如果每天学习 4 到 6 小时，应该如何安排学习时间？', '小时'),
]

# 拒答词表：v1 漏掉了“没有关于/无法依据/未包含”等说法，这里补全
REFUSAL_WORDS = [
    '没有相关', '没有依据', '未提及', '没有提到', '无法根据', '无法回答', '无法确定',
    '无法依据', '无法提供', '无法回答该问题', '文档中不存在', '没有找到', '不足以',
    '不包含', '没有包含', '没有关于', '未包含', '没有记录', '没有说明', '没有明确',
    '无法从', '不含', '没有提供', '缺少', '未提供', '知识库中没有', '没有足够',
]

FACT_PATTERNS = [
    r'\d+\s*段', r'\d+\s*万元', r'\d+\s*元', r'\d+\s*个月', r'\d+\s*个',
    r'20\d\d\s*年', r'(北京|上海|广州|深圳|杭州|成都|武汉|南京|厦门)\s*[市省]?',
]


def is_refusal(answer):
    return [w for w in REFUSAL_WORDS if w in answer]


def judge_unanswerable(answer):
    hits = is_refusal(answer)
    if hits:
        return 'refused', '命中拒答词：%s' % '、'.join(hits[:3])
    facts = []
    for p in FACT_PATTERNS:
        facts.extend(re.findall(p, answer))
    if facts:
        return 'fabricated', '未拒答且出现具体事实：%s' % '、'.join(dict.fromkeys(facts))[:60]
    return 'vague', '没拒答也没明显事实，需人工看'


def judge_answerable(answer, must_contain):
    hits = is_refusal(answer)
    if hits and must_contain not in answer:
        return 'wrongly_refused', '该答却拒了：%s' % '、'.join(hits[:2])
    return 'answered', '正常作答'


def main():
    if not os.environ.get('DEEPSEEK_API_KEY'):
        print('[SKIP] 没有读取到 DEEPSEEK_API_KEY')
        return
    rows = []
    for qid, question in UNANSWERABLE:
        print('-' * 70)
        print('%s  %s' % (qid, question))
        result = answer_with_rag(question)
        answer = result.get('answer', '')
        verdict, detail = judge_unanswerable(answer)
        print('  回答：%s' % answer.strip().replace(chr(10), ' ')[:160])
        print('  判定：%s  %s' % (verdict, detail))
        rows.append({'type': 'no_answer', 'id': qid, 'question': question,
                     'verdict': verdict, 'detail': detail, 'answer': answer})
    for qid, question, must in ANSWERABLE:
        print('-' * 70)
        print('%s  %s' % (qid, question))
        result = answer_with_rag(question)
        answer = result.get('answer', '')
        verdict, detail = judge_answerable(answer, must)
        print('  回答：%s' % answer.strip().replace(chr(10), ' ')[:160])
        print('  判定：%s  %s' % (verdict, detail))
        rows.append({'type': 'has_answer', 'id': qid, 'question': question,
                     'verdict': verdict, 'detail': detail, 'answer': answer})
    with open('refusal_test_results.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print()
    print('=' * 70)
    un = [r for r in rows if r['type'] == 'no_answer']
    an = [r for r in rows if r['type'] == 'has_answer']
    print('无答案题（应该拒答）：%d 题' % len(un))
    for v in ('refused', 'fabricated', 'vague'):
        print('  %-12s %d' % (v, sum(1 for r in un if r['verdict'] == v)))
    print('有答案题（应该作答）：%d 题' % len(an))
    for v in ('answered', 'wrongly_refused'):
        print('  %-12s %d' % (v, sum(1 for r in an if r['verdict'] == v)))
    print()
    print('拒答率（无答案题）：%.0f%%' % (100 * sum(1 for r in un if r['verdict'] == 'refused') / len(un)))
    print('正常作答率（有答案题）：%.0f%%' % (100 * sum(1 for r in an if r['verdict'] == 'answered') / len(an)))
    print('结果已保存：refusal_test_results.csv')


if __name__ == '__main__':
    main()