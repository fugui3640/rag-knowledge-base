
from pathlib import Path

# 获取当前 Python 文件所在的文件夹
project_dir = Path(__file__).parent

# 找到知识库文件
file_path = project_dir / "knowledge.txt"

# 读取文件内容
text = file_path.read_text(encoding="utf-8")

# 打印读取结果
print("===== 知识库内容 =====")
print(text)
print("======================")
print("文档读取成功！")
