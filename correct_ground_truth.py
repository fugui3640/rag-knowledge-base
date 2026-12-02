
import json

filename = "新建 文本文档.txt"

corrected = {
    "Q01": [("knowledge.txt", 2)],
    "Q02": [(filename, 1), (filename, 2)],
    "Q03": [(filename, 5)],
    "Q04": [(filename, 7)],
    "Q05": [(filename, 9)],
    "Q06": [(filename, 11)],
    "Q07": [(filename, 15)],
    "Q08": [(filename, 14)],
    "Q09": [(filename, 25)],
    "Q10": [(filename, 23), (filename, 24)],
}

with open("test_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

for item in questions:
    question_id = item["id"]
    if question_id not in corrected:
        raise ValueError(f"缺少标注：{question_id}")

    item["relevant_chunks"] = [
        {"filename": name, "chunk_index": index}
        for name, index in corrected[question_id]
    ]

with open("test_questions.json", "w", encoding="utf-8") as f:
    json.dump(questions, f, ensure_ascii=False, indent=2)

print("测试集标注修正完成！")
