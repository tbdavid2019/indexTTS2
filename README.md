---
title: "IndexTTS: An Industrial-Level Controllable and Efficient Zero-Shot Text-To-Speech System"
emoji: "🎙"
colorFrom: "gray"
colorTo: "pink"
python_version: "3.10"
sdk: "gradio"
sdk_version: "5.23.0"
app_file: webui.py
pinned: false
models:
  - "IndexTeam/Index-TTS"
---

<div align="center">
<img src='assets/index_icon.png' width="250"/>
</div>


<h2><center>IndexTTS: An Industrial-Level Controllable and Efficient Zero-Shot Text-To-Speech System</h2>

<p align="center">
<a href='https://arxiv.org/abs/2502.05512'><img src='https://img.shields.io/badge/ArXiv-2502.05512-red'></a>

## 👉🏻 IndexTTS 👈🏻

### 🚀 快速啟動

#### 🖥️ 本機開發（推薦使用 HTTP）
```bash
# 激活環境並啟動
conda activate index-tts
python webui.py

# 訪問 http://127.0.0.1:7860
```

#### 🌐 遠程訪問
```bash
# 先激活環境，然後背景執行
conda activate index-tts
nohup python webui.py > webui.log 2>&1 &
```

#### 📺 使用 Screen 管理（推薦）
```bash
# 創建一個新的 screen 會話
screen -S indextts

# 在 screen 中激活環境並運行
conda activate index-tts
python webui.py

# 按 Ctrl+A 然後按 D 來分離（detach）
# 這樣就能退出 CLI 但程序繼續運行
# 以後如果要回去看執行狀況，可以輸入：
screen -r indextts
```
