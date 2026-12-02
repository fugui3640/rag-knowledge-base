# -*- coding: utf-8 -*-
"""前端样式回归测试：把 index.html 复制一份并注入自动提问脚本，用 Chrome 无头截图。

用法：
  1. 先启动服务：python -m uvicorn app:app
  2. 运行：python test_frontend_visual.py
  3. 查看生成的 frontend_visual_check.png
"""
import io, sys, subprocess, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path

BASE = Path(__file__).parent
SRC = BASE / 'static' / 'index.html'
TMP = BASE / '_frontend_visual_probe.html'
SHOT = BASE / 'frontend_visual_check.png'
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

INJECT = chr(10).join([
    '<script>',
    '  window.addEventListener("load", function () {',
    '    var q = document.getElementById("question");',
    '    q.value = "RAG 的基本原理是什么";',
    '    askQuestion();',
    '  });',
    '</script>',
    '</body>',
])

def main():
    if not Path(CHROME).exists():
        print('未找到 Chrome，跳过截图测试')
        return
    html = SRC.read_text(encoding='utf-8').replace('</body>', INJECT)
    TMP.write_text(html, encoding='utf-8')
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--hide-scrollbars',
                    '--window-size=1020,1300', '--virtual-time-budget=60000',
                    '--screenshot=%s' % SHOT, TMP.as_uri()], capture_output=True)
    TMP.unlink(missing_ok=True)
    print('截图已生成：%s' % SHOT.name)
    print('检查点：AI 回答区是否出现红色错误框（.error-box）')


if __name__ == '__main__':
    main()