import google.generativeai as genai
import os
from dotenv import load_dotenv

# .envを読み込む
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("エラー: .envファイルにAPIキーがありません")
else:
    genai.configure(api_key=api_key)
    print("=== 利用可能なGeminiモデル一覧 ===")
    try:
        for m in genai.list_models():
            # コンテンツ生成（チャット）に使えるモデルだけ表示
            if 'generateContent' in m.supported_generation_methods:
                print(f"- {m.name}")
    except Exception as e:
        print(f"エラーが発生しました: {e}")