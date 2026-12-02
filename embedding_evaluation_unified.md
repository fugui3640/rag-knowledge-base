# Embedding 检索评测（统一 Ground Truth）

- 检索函数：embedding_search.retrieve_embedding_chunks()，实际检索 Top-5
- Ground Truth：relevant_chunks_v2.json（与关键词评测完全相同）
- 主指标 K：3，其余 K 见 evaluation_all.csv

| 指标 | 值 |
|---|---|
| Hit@3 | 0.8000 |
| Precision@3 | 0.2667 |
| Recall@3 | 0.7500 |
| MRR@3 | 0.7000 |
| MAP@3 | 0.7000 |
| nDCG@3 | 0.4940 |

## 逐题

### Q01 RAG 的基本思路是什么？

- Ground Truth：I1=knowledge.txt#0(L0)/knowledge.txt#1(L2)/knowledge.txt#2(L1)/新建 文本文档.txt#11(L1)/新建 文本文档.txt#76(L1)/新建 文本文档.txt#77(L1)/新建 文本文档.txt#9(L1)
- 检索结果：knowledge.txt#1[L2, score=0.5798] > 新建 文本文档.txt#7[L0, score=0.5786] > 新建 文本文档.txt#9[L1, score=0.5684] > 新建 文本文档.txt#77[L1, score=0.567] > 新建 文本文档.txt#6[L0, score=0.5636]
- Hit@3=1  MRR@3=1.00  nDCG@3=1.00

### Q02 目前从零准备 AI 应用开发实习，整体需要经历哪些阶段？

- Ground Truth：I1=新建 文本文档.txt#0(L1)/新建 文本文档.txt#1(L2)/新建 文本文档.txt#2(L2)/新建 文本文档.txt#3(L1)/新建 文本文档.txt#4(L1) ; I2=新建 文本文档.txt#16(L2)/新建 文本文档.txt#17(L2)/新建 文本文档.txt#18(L1)/新建 文本文档.txt#24(L1)/新建 文本文档.txt#25(L1)
- 检索结果：新建 文本文档.txt#16[L2, score=0.7287] > 新建 文本文档.txt#0[L1, score=0.7259] > 新建 文本文档.txt#18[L1, score=0.6958] > 新建 文本文档.txt#1[L2, score=0.6877] > 新建 文本文档.txt#24[L1, score=0.6723]
- Hit@3=1  MRR@3=1.00  nDCG@3=0.47

### Q03 学习 Python 基础时，需要掌握哪些核心知识？

- Ground Truth：I1=knowledge.txt#1(L0)/新建 文本文档.txt#1(L0)/新建 文本文档.txt#4(L2)/新建 文本文档.txt#5(L2)/新建 文本文档.txt#6(L1)/新建 文本文档.txt#7(L1)
- 检索结果：新建 文本文档.txt#6[L1, score=0.6407] > 新建 文本文档.txt#1[L0, score=0.6265] > knowledge.txt#1[L0, score=0.6256] > 新建 文本文档.txt#4[L2, score=0.6225] > 新建 文本文档.txt#77[L0, score=0.6206]
- Hit@3=0  MRR@3=0.00  nDCG@3=0.00

### Q04 开发 FastAPI 后端服务，需要掌握哪些 HTTP 和接口相关知识？

- Ground Truth：I1=knowledge.txt#1(L0)/新建 文本文档.txt#2(L1)/新建 文本文档.txt#6(L2)/新建 文本文档.txt#7(L2)/新建 文本文档.txt#8(L1)/新建 文本文档.txt#9(L0)
- 检索结果：新建 文本文档.txt#2[L1, score=0.6559] > 新建 文本文档.txt#7[L2, score=0.6411] > 新建 文本文档.txt#12[L0, score=0.6289] > 新建 文本文档.txt#6[L2, score=0.6247, 重叠冗余] > 新建 文本文档.txt#25[L0, score=0.6087]
- Hit@3=1  MRR@3=0.50  nDCG@3=0.39

### Q05 当前 RAG 项目的基础流程是什么？现有检索方式有什么不足？

- Ground Truth：I1=新建 文本文档.txt#11(L1)/新建 文本文档.txt#21(L0)/新建 文本文档.txt#23(L1)/新建 文本文档.txt#8(L2)/新建 文本文档.txt#9(L2)
- 检索结果：新建 文本文档.txt#9[L2, score=0.6897] > 新建 文本文档.txt#8[L2, score=0.6772, 重叠冗余] > 新建 文本文档.txt#23[L1, score=0.6698] > 新建 文本文档.txt#4[L0, score=0.6503] > knowledge.txt#1[L0, score=0.6456]
- Hit@3=1  MRR@3=1.00  nDCG@3=0.61

### Q06 RAG 项目从基础原型到完整应用，计划分为哪些升级版本？

- Ground Truth：I1=新建 文本文档.txt#10(L2)/新建 文本文档.txt#11(L1)/新建 文本文档.txt#23(L1)/新建 文本文档.txt#25(L0)/新建 文本文档.txt#8(L1)/新建 文本文档.txt#9(L2)
- 检索结果：新建 文本文档.txt#23[L1, score=0.6267] > 新建 文本文档.txt#4[L0, score=0.6099] > knowledge.txt#0[L0, score=0.5849] > 新建 文本文档.txt#9[L2, score=0.5848] > 新建 文本文档.txt#77[L0, score=0.5846]
- Hit@3=0  MRR@3=0.00  nDCG@3=0.00

### Q07 一个可以用于展示和求职的个人知识库问答系统，应该具备哪些功能？

- Ground Truth：I1=新建 文本文档.txt#10(L1)/新建 文本文档.txt#13(L1)/新建 文本文档.txt#14(L2)/新建 文本文档.txt#15(L2)
- 检索结果：新建 文本文档.txt#14[L2, score=0.601] > 新建 文本文档.txt#11[L0, score=0.5998] > 新建 文本文档.txt#8[L0, score=0.5892] > knowledge.txt#1[L0, score=0.584] > 新建 文本文档.txt#2[L0, score=0.5771]
- Hit@3=1  MRR@3=1.00  nDCG@3=0.61

### Q08 AI 应用开发项目需要补充哪些数据库和工程化能力？

- Ground Truth：I1=knowledge.txt#1(L0)/新建 文本文档.txt#12(L2)/新建 文本文档.txt#13(L2)/新建 文本文档.txt#19(L1)/新建 文本文档.txt#23(L1)/新建 文本文档.txt#3(L1)
- 检索结果：新建 文本文档.txt#12[L2, score=0.7031] > 新建 文本文档.txt#11[L0, score=0.651] > 新建 文本文档.txt#2[L0, score=0.6374] > 新建 文本文档.txt#23[L1, score=0.6228] > 新建 文本文档.txt#3[L1, score=0.6097]
- Hit@3=1  MRR@3=1.00  nDCG@3=0.61

### Q09 目前项目已经具备哪些能力，还有哪些方面需要继续完善？

- Ground Truth：I1=knowledge.txt#2(L1)/新建 文本文档.txt#22(L1)/新建 文本文档.txt#23(L2)/新建 文本文档.txt#24(L1)/新建 文本文档.txt#25(L1)
- 检索结果：knowledge.txt#2[L1, score=0.7101] > 新建 文本文档.txt#23[L2, score=0.6739] > 新建 文本文档.txt#22[L1, score=0.6121] > 新建 文本文档.txt#15[L0, score=0.5928] > 新建 文本文档.txt#24[L1, score=0.5858]
- Hit@3=1  MRR@3=0.50  nDCG@3=0.63

### Q10 如果每天学习 4 到 6 小时，应该如何安排学习时间？

- Ground Truth：I1=新建 文本文档.txt#16(L0)/新建 文本文档.txt#20(L0)/新建 文本文档.txt#21(L2)/新建 文本文档.txt#22(L2)/新建 文本文档.txt#23(L0)
- 检索结果：新建 文本文档.txt#21[L2, score=0.6163] > knowledge.txt#1[L0, score=0.5168] > 新建 文本文档.txt#77[L0, score=0.5017] > 新建 文本文档.txt#16[L0, score=0.4942] > 新建 文本文档.txt#22[L2, score=0.4941, 重叠冗余]
- Hit@3=1  MRR@3=1.00  nDCG@3=0.61
