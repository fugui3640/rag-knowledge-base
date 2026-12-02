# -*- coding: utf-8 -*-
# 一个最小演示：同样的答案，换切分方式，能不能被检索到
# 不需要看懂实现，直接看输出
import rag

text = (
    '阶段一：补齐 Python 基础。'
    '你需要掌握：变量、字符串、数字、布尔值。if、for、while。'
    '列表、字典、集合。函数、参数、返回值。模块导入、文件读取。'
    '异常处理。JSON 数据处理。基础面向对象。pip、虚拟环境、依赖管理。'
)
question = '学习 Python 基础时，需要掌握哪些核心知识？'

def chunks_by_fixed(text, size=60):
    out, start = [], 0
    while start < len(text):
        out.append(text[start:start + size])
        if start + size >= len(text):
            break
        start = start + size - 10
    return out

def chunks_by_paragraph(text):
    return [text]

print('问题：', question)
print('原文长度：%d 字' % len(text))
print()
for label, func in (('按字数硬切（每 60 字一张纸条）', chunks_by_fixed), ('按段落切（一条完整答案）', chunks_by_paragraph)):
    print('=' * 60)
    print(label)
    for i, c in enumerate(func(text)):
        print('  第%d张：%s' % (i + 1, c))
        print('       → 这张纸条能完整回答吗？', '能' if ('变量' in c and '依赖管理' in c) else '不能，缺了一半')
    print()