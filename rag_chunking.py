# -*- coding: utf-8 -*-
# 段落感知切分（对照实验用，不修改 rag.split_text）
# 规则：空行分段；markdown 标题单独成块；代码块合并不切；表格整块保留；
#       中文编号标题与后 3 段合并；超长段落按句切；每块加文档标题作前缀。
import re

MAX_PARA = 400
NL = chr(10)
NL2 = chr(10) * 2

HEADING_RE = re.compile(
    '^(?:[一二三四五六七八九十]+、|阶段[一二三四五六七八九十]|[0-9]+[.、]'
    '\\s*\\S|问题[一二三四五六七八九十]+：|第[一二三四五六七八九十]+步|PS [A-Z]:)'
)
LEADING_SKIP = re.compile('^(?:阶段[一二三四五六七八九十]|[一二三四五六七八九十]+、|[0-9]+[.、]|问题[一二三四五六七八九十]+：)')
CODE_OR_CMD_RE = re.compile('^(?:PS [A-Z]:|Get-Content|import |from |def |class |#!|\\{|notepad )')
CODE_MARKERS = ('import ', 'from ', 'def ', 'class ', 'return ', 'if ', 'for ', 'while ', 'try:',
                'except', '@app.', 'print(', 'api_key', 'client = ', 'response = ', 'PS ')


def doc_title(text):
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('# '):
            return line[2:].strip()
        if CODE_OR_CMD_RE.match(line) or not re.search('[\u4e00-\u9fff]', line):
            return ''
        # 合格线：标题应当是短句或短语，不含句末标点
        if len(line) > 40 or any(ch in line for ch in '。？！?!'):
            return ''
        return line
    return ''


def _is_code(block):
    rows = [l for l in block.splitlines() if l.strip()]
    if not rows:
        return False
    hits = 0
    for l in rows:
        if l.strip().startswith(CODE_MARKERS) or l.startswith(('    ', '\\t')):
            hits += 1
    return hits >= max(2, len(rows) * 0.4)


def _is_table(block):
    return any('\\t' in l for l in block.splitlines() if l.strip())


def _split_long(block):
    if len(block) <= MAX_PARA:
        return [block]
    out, buf = [], ''
    for piece in re.split('(?<=[。！？!?])', block):
        if buf and len(buf) + len(piece) > MAX_PARA:
            out.append(buf)
            buf = piece
        else:
            buf += piece
    if buf.strip():
        out.append(buf)
    return [b.strip() for b in out if b.strip()]


def split_paragraphs(text):
    blocks = [b for b in text.split(NL2) if b.strip()]
    chunks = []
    i = 0
    while i < len(blocks):
        block = blocks[i]
        stripped = block.strip()
        if stripped.startswith('#'):
            chunks.append(stripped)
            i += 1
            continue
        if _is_code(block):
            merged = block
            while i + 1 < len(blocks) and _is_code(blocks[i + 1]) and len(merged) + len(blocks[i + 1]) + 2 <= MAX_PARA:
                i += 1
                merged += NL2 + blocks[i]
            chunks.append(merged.strip())
            i += 1
            continue
        if _is_table(block):
            chunks.append(stripped)
            i += 1
            continue
        if HEADING_RE.match(stripped) and len(stripped) <= 60:
            merged = stripped
            j = i + 1
            while j < len(blocks) and j - i <= 3:
                nxt = blocks[j].strip()
                if LEADING_SKIP.match(nxt) or _is_table(blocks[j]) or nxt.startswith('#') or _is_code(blocks[j]):
                    break
                if len(merged) + len(nxt) + 2 > MAX_PARA:
                    break
                merged += NL + nxt
                j += 1
            chunks.append(merged)
            i = j
            continue
        chunks.extend(_split_long(stripped))
        i += 1
    return [c for c in chunks if c]


CN_NUM = '一二三四五六七八九十'
OUTER_HEAD_RE = re.compile('^(?:[' + CN_NUM + ']+、|[0-9]+[.、])')
INNER_HEAD_RE = re.compile('^(?:阶段[' + CN_NUM + ']|第[' + CN_NUM + ']+步)')


def _headings_in(body):
    """取一段开头 3 行里像标题的行，返回 [(层级, 标题)]，层级 2 比 1 更内层。"""
    found = []
    for line in body.split(NL)[:3]:
        line = line.strip().rstrip('：:')
        if not line or len(line) > 40:
            continue
        # 标题不能以句号结尾，也不能太长（编号列表项不算标题）
        if line.endswith('。') or len(line) > 30:
            continue
        if INNER_HEAD_RE.match(line):
            found.append((2, line))
        elif OUTER_HEAD_RE.match(line):
            found.append((1, line))
    return found


def build_paragraph_chunks(filename, text):
    """每段加两个前缀：文档标题（若有）+ 所属章节（最内层标题）。
    章节前缀解决“知识点罗列段看不出属于哪个阶段”的问题。"""
    title = doc_title(text)
    doc_prefix = ('《%s》' % title) if title else ''
    outer = inner = ''
    chunks = []
    for index, body in enumerate(split_paragraphs(text)):
        for level, head in _headings_in(body):
            if level == 2:
                inner = head
            else:
                outer = head
                inner = ''
        section = inner or outer
        if body.startswith('#'):
            content = body
        else:
            content = (doc_prefix + body) if doc_prefix else body
            if section and section not in body[:60]:
                content = '【' + section + '】' + content
        chunks.append({'filename': filename, 'index': index, 'text': content})
    return chunks
