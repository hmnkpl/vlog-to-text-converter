import platform
import os
import psutil

def get_system_info():
    sys_name = platform.system()
    machine = platform.machine()
    proc = platform.processor()
    cpu_count = os.cpu_count() or "Unknown"
    
    mac_ver = ""
    if sys_name == "Darwin":
        mac_ver = f" (macOS {platform.mac_ver()[0]})"
    
    total_ram_bytes = psutil.virtual_memory().total
    ram_gb = total_ram_bytes / (1024 ** 3)
    
    return {
        "os": f"{sys_name}{mac_ver}",
        "architecture": machine,
        "processor": proc,
        "cpu_cores": cpu_count,
        "ram_gb": round(ram_gb, 2)
    }

def generate_prompt(info):
    prompt = f"""私のPCのスペックは以下の通りです。

- OS: {info['os']}
- CPUアーキテクチャ: {info['architecture']}
- プロセッサ: {info['processor']}
- 論理コア数: {info['cpu_cores']} コア
- 実装メモリ (RAM): {info['ram_gb']} GB

このPC上で、Pythonの `faster-whisper` を用いて、5分〜長尺の動画の文字起こしバッチ処理を行っています。
処理速度と精度のバランスが取れ、かつこのPCスペックで効率よく動作・実行完了する以下の設定値を提案してください。

提案してほしい設定項目：
- WHISPER_MODEL_SIZE (例: base, small, medium, large-v3 など)
- WHISPER_COMPUTE_TYPE (例: int8, float16, float32 など)
- WHISPER_DEVICE (例: cpu, cuda, mps, auto など) ※MacでCTranslate2利用の場合は基本cpuが安全です

提案の際は、そのまま `.mise.toml` にコピペできるよう、以下のTOML形式の `[env]` ブロックとしてコードブロックで出力してください。

```toml
[env]
WHISPER_MODEL_SIZE = "..."
WHISPER_COMPUTE_TYPE = "..."
WHISPER_DEVICE = "..."
```
"""
    return prompt

if __name__ == "__main__":
    print("-" * 60)
    print("以下のプロンプトをコピーしてAI (Gemini等) に質問・相談してください")
    print("-" * 60 + "\n")
    print(generate_prompt(get_system_info()))
    print("-" * 60)
