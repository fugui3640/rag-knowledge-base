
from fastembed import TextEmbedding

print("正在加载中文 Embedding 模型...")

model = TextEmbedding(
    model_name="BAAI/bge-small-zh-v1.5"
)

texts = [
    "RAG 是先检索外部知识，再让大语言模型结合资料回答问题。",
    "Python 是一种常用的编程语言。",
    "向量检索通过计算文本向量之间的相似度寻找相关内容。"
]

print("正在生成文本向量...")

embeddings = list(model.embed(texts))

print("\n模型测试成功！")
print("文本数量：", len(embeddings))
print("向量维度：", len(embeddings[0]))
print("第一条向量前5个数值：", embeddings[0][:5])
