# -*- coding: utf-8 -*-
"""
Streamlit 演示界面。

启动：
    streamlit run streamlit_app.py
"""
import os
import time
import streamlit as st

from rag import answer_with_rag
from app_errors import AppError
from retrieval_cache import stats as cache_stats

st.set_page_config(page_title="知识库问答 · RAG", page_icon="📚", layout="wide")

st.title("📚 知识库问答系统")
st.caption("基于 RAG：段落切分 → 混合召回 → Cross-Encoder 精排 → DeepSeek 生成")

with st.sidebar:
    st.header("⚙️ 运行状态")
    has_key = bool(os.getenv("DEEPSEEK_API_KEY"))
    st.write("API Key", "✅ 已配置" if has_key else "❌ 未配置")
    if not has_key:
        st.warning("请先设置环境变量 DEEPSEEK_API_KEY")

    if st.button("刷新缓存统计"):
        st.rerun()
    try:
        s = cache_stats()
        st.metric("缓存命中率", "%.0f%%" % (s['hit_rate'] * 100))
        st.caption("命中 %d 次 / 未命中 %d 次 · 容量 %d/%d" % (s['hit'], s['miss'], s['size'], s['max']))
        st.caption("知识库指纹：%s" % s['knowledge_fp'])
    except Exception:
        pass

    st.divider()
    st.subheader("📤 上传知识库文档")
    st.caption("仅支持 TXT，单个不超过 5MB。上传后自动重建索引。")
    uploaded = st.file_uploader("选择 TXT 文件", type=["txt"], key="kb_uploader")
    if uploaded is not None:
        if st.button("上传并重建索引", key="do_upload", type="primary", use_container_width=True):
            with st.spinner("正在保存并重建索引…（首次加载模型约需 10 秒）"):
                try:
                    from knowledge_updater import save_upload, rebuild_index
                    info = save_upload(uploaded.name, uploaded.getvalue())
                    stats = rebuild_index()
                    st.success(
                        "已上传 `%s`（%d 字节），索引已重建：%d 篇文档 / %d 个片段。"
                        % (info["filename"], info["size"], stats["documents"], stats["chunks"])
                    )
                    # 重建后清空对话，避免旧答案与新知识库混淆
                    st.session_state.history = []
                    st.rerun()
                except Exception as exc:
                    st.error("上传失败：%s" % exc)

    st.divider()
    st.subheader("💡 试试这些问题")
    # 示例问题从当前知识库动态生成，上传新文档后会自动更新
    # 仓库内知识库内容已做去敏处理，此处仅清理空白与控制字符
    def _clean(s):
        return "".join(ch for ch in s if ch.isprintable()).strip()
    try:
        from rag import load_documents
        examples = []
        for doc in load_documents():
            first_line = _clean(doc["text"].strip().splitlines()[0].strip()[:30])
            if len(first_line) >= 4:
                examples.append("介绍下「%s」" % first_line.strip("《》"))
        examples = examples[:6] or ["知识库里主要有哪些内容？"]
    except Exception:
        examples = ["知识库里主要有哪些内容？"]
    st.caption("根据当前知识库自动生成，上传新文档后会变化")
    picked = None
    for i, ex in enumerate(examples):
        if st.button(ex, key="ex%d" % i, use_container_width=True):
            picked = ex

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("输入你的问题…") or picked

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.spinner("检索中…（首次加载模型约需 10 秒）"):
        t0 = time.perf_counter()
        try:
            result = answer_with_rag(question)
            err = None
        except AppError as exc:
            result = None
            err = (exc.status_code, exc.code, exc.public_message)
        except Exception as exc:
            result = None
            err = (500, "internal_error", "服务器内部错误：%s" % type(exc).__name__)
        elapsed = time.perf_counter() - t0
    st.session_state.history.append({"role": "assistant", "content": result, "error": err, "elapsed": elapsed})

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.write(msg["content"])
            continue

        if msg["error"]:
            code, err_code, text = msg["error"]
            st.error("%s\n\n`HTTP %d · %s`" % (text, code, err_code))
            continue

        res = msg["content"]
        status = res.get("status", "ok")
        if status == "no_result":
            st.warning(res.get("answer", "知识库中没有检索到相关内容。"))
        else:
            st.markdown(res.get("answer", ""))

        ret = res.get("retrieval") or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("总耗时", "%.1f s" % msg["elapsed"])
        c2.metric("检索耗时", "%.0f ms" % ret.get("retrieval_ms", 0))
        c3.metric("检索缓存", "命中" if ret.get("cache_hit") else "未命中")

        sources = res.get("sources") or []
        if sources:
            with st.expander("📎 参考来源（%d 条）" % len(sources), expanded=True):
                for i, src in enumerate(sources, 1):
                    title = "%d. `%s` · 片段 #%d" % (i, src.get("filename"), src.get("chunk_index"))
                    st.markdown("**%s**" % title)
                    rr = src.get("rerank_score")
                    st.caption("检索分 %s%s" % (src.get("score"), (" · 精排分 %s" % rr) if rr is not None else ""))
                    st.text((src.get("text") or "")[:600])
                    if i < len(sources):
                        st.divider()
        else:
            st.caption("没有检索到相关文档片段。")