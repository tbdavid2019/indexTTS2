import os
import shutil
import threading
import time
import sys
import glob

from huggingface_hub import snapshot_download

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
sys.path.append(os.path.join(current_dir, "indextts"))

import gradio as gr
from indextts.infer import IndexTTS
from tools.i18n.i18n import I18nAuto

i18n = I18nAuto(language="zh_CN")
MODE = 'local'

# 檢查必要的模型檔案是否存在
checkpoints_dir = "checkpoints"
required_files = [
    "config.yaml",
    "gpt.pth", 
    "dvae.pth",
    "bigvgan_generator.pth",
    "bpe.model",
    "unigram_12000.vocab"
]

def check_model_files():
    """檢查所有必要的模型檔案是否存在"""
    if not os.path.exists(checkpoints_dir):
        return False
    
    for file in required_files:
        file_path = os.path.join(checkpoints_dir, file)
        if not os.path.exists(file_path):
            print(f"缺少檔案: {file}")
            return False
    return True

# 添加環境變數控制，完全跳過 HuggingFace 下載
SKIP_DOWNLOAD = os.environ.get('SKIP_DOWNLOAD', 'false').lower() == 'true'

if SKIP_DOWNLOAD:
    print("✓ 跳過模型下載檢查（使用環境變數 SKIP_DOWNLOAD=true）")
elif not check_model_files():
    print("正在下載模型檔案，首次啟動可能需要較長時間...")
    # 添加離線模式，避免每次都檢查遠端版本
    snapshot_download("IndexTeam/IndexTTS-1.5", local_dir=checkpoints_dir, local_files_only=False)
    print("模型檔案下載完成！")
else:
    print("✓ 所有模型檔案已存在，跳過下載")

# 延遲載入：只在真正需要時才載入模型
tts = None
normalizer_loaded = False

def get_tts_model():
    """懶載入 TTS 模型"""
    global tts, normalizer_loaded
    
    if tts is None:
        print("正在載入 TTS 模型...")
        tts = IndexTTS(model_dir="checkpoints", cfg_path="checkpoints/config.yaml")
        print("TTS 模型載入完成！")
    
    if not normalizer_loaded:
        print("正在載入 TextNormalizer...")
        tts.load_normalizer()
        normalizer_loaded = True
        print("TextNormalizer 載入完成！")
    
    return tts

print("IndexTTS WebUI 準備就緒！模型將在首次使用時載入。")

os.makedirs("outputs/tasks",exist_ok=True)
os.makedirs("prompts",exist_ok=True)

def infer(voice, text, output_path=None):
    tts_model = get_tts_model()  # 只在這裡才載入模型
    if not tts_model:
        raise Exception("Model not loaded")
    
    if not output_path:
        # 清理舊的音訊檔案（在根目錄）
        old_files = glob.glob("generated_*.wav")
        for old_file in old_files:
            try:
                os.remove(old_file)
                print(f"已刪除舊檔案: {old_file}")
            except Exception as e:
                print(f"刪除舊檔案失敗: {e}")
        
        # 生成新的檔案名（在根目錄）
        output_path = f"generated_{int(time.time())}.wav"
    
    print(f"開始生成音訊，輸出路徑: {output_path}")
    tts_model.infer(voice, text, output_path)
    return output_path

def tts_api(voice, text):
    try:
        output_path = infer(voice, text)
        with open(output_path, "rb") as f:
            audio_bytes = f.read()
        return (200, {}, audio_bytes)
    except Exception as e:
        return (500, {"error": str(e)}, None)

def gen_single(prompt, text):
    if not prompt:
        gr.Warning("請先上傳參考音訊檔案！")
        return gr.update(visible=False)
    
    if not text or text.strip() == "":
        gr.Warning("請輸入要合成的文字！")
        return gr.update(visible=False)
    
    try:
        # 檢查是否需要載入模型
        global tts, normalizer_loaded
        if tts is None:
            gr.Info("首次使用，正在載入模型，約需 10-20 秒...")
        elif not normalizer_loaded:
            gr.Info("正在載入文字處理器，約需 1-2 分鐘...")
        else:
            gr.Info("正在生成語音，請稍候...")
            
        output_path = infer(prompt, text)
        print(f"生成的音訊檔案路徑: {output_path}")
        print(f"檔案是否存在: {os.path.exists(output_path)}")
        
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            print(f"檔案大小: {file_size} bytes")
            gr.Info("語音生成完成！")
            return gr.update(value=output_path, visible=True)
        else:
            gr.Error("音訊檔案生成失敗！")
            return gr.update(visible=False)
            
    except Exception as e:
        print(f"生成錯誤: {e}")
        gr.Error(f"生成失敗：{str(e)}")
        return gr.update(visible=False)

def update_prompt_audio():
    update_button = gr.update(interactive=True)
    return update_button

with gr.Blocks(title="IndexTTS - 語音合成系統") as demo:
    mutex = threading.Lock()
    gr.HTML('''
    <h2><center>IndexTTS: 改寫 by DAVID888 </h2>
    <p align="center">
    <a href='https://arxiv.org/abs/2502.05512'><img src='https://img.shields.io/badge/ArXiv-2502.05512-red'></a>
    </p>
    <p align="center">🎙️ 高品質零樣本語音合成 | 支援中英文混合 | 可控制語調和停頓</p>
    ''')
    
    with gr.Tab("🎵 音訊生成"):
        gr.Markdown("### 📝 使用說明")
        gr.Markdown("""
        1. **上傳參考音訊**：選擇一個 3-10 秒的清晰語音檔案作為聲音參考
        2. **輸入目標文字**：輸入您想要合成的文字內容（支援中英文混合）
        3. **生成語音**：點擊按鈕開始合成
        
        💡 **Tips**：
        - 首次使用需要載入模型，約需 1-3 分鐘
        - 後續使用會快很多！
        - 參考音訊品質越高，合成效果越好
        """)
        
        # 添加模型狀態指示
        model_status = gr.Markdown("🔄 **模型狀態**：未載入（將在首次使用時自動載入）", elem_id="model_status")
        
        with gr.Row():
            with gr.Column():
                prompt_audio = gr.Audio(
                    label="🎤 參考音訊檔案 (上傳 3-10 秒的清晰語音檔案)", 
                    sources=["upload", "microphone"],
                    type="filepath"
                )
                
            with gr.Column():
                input_text_single = gr.Textbox(
                    label="📝 目標文字 (支援中英文混合，可使用標點符號控制停頓)", 
                    placeholder="請輸入要合成的文字內容...",
                    lines=3
                )
        
        with gr.Row():
            gen_button = gr.Button(
                "🚀 生成語音", 
                variant="primary", 
                size="lg",
                interactive=True
            )
        
        with gr.Row():
            output_audio = gr.Audio(
                label="🎵 生成結果 (生成完成後可在此播放和下載)", 
                type="filepath",
                visible=True
            )

    prompt_audio.upload(update_prompt_audio,
                         inputs=[],
                         outputs=[gen_button])

    gen_button.click(gen_single,
                     inputs=[prompt_audio, input_text_single],
                     outputs=[output_audio])

    # 移除 Interface 相关内容，避免重复渲染
    # 只保留 Blocks demo，UI和API共用
    # 这样既有UI，也能通过Gradio HTTP API调用
    # 通过POST /run/predict即可API调用

    # 移除 add_api_route 和 mount_gradio_app，Spaces 不支持

def main():
    print("🚀 IndexTTS WebUI 快速啟動完成！")
    print("📱 請在瀏覽器中訪問：http://127.0.0.1:7860")
    print("⚡ 模型將在首次使用時載入，請耐心等待")
    demo.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    main()