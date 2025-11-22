import streamlit as st
import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from janome.tokenizer import Tokenizer
from janome.analyzer import Analyzer
from janome.tokenfilter import POSStopFilter

# .envファイルをロードして環境変数を設定
load_dotenv()

# --- Google APIキーの設定 ---
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("APIキーが見つかりません。.envファイルに GOOGLE_API_KEY が正しく設定されているか確認してください。")
    st.stop()
else:
    genai.configure(api_key=api_key)
    # st.write("Google APIキーを設定しました。") # 動作確認用

# --- Janome（形態素解析）の準備 ---
@st.cache_resource
def get_janome_analyzer():
    # 「の」「は」「です」などの助詞・助動詞を除外するフィルタ
    token_filters = [POSStopFilter(['助詞', '助動詞', '記号'])]
    return Analyzer(token_filters=token_filters)

analyzer = get_janome_analyzer()

def tokenize_japanese(text):
    """
    Janomeを使って日本語のテキストを単語に分割し、わかち書きを返す。
    """
    tokens = [token.surface for token in analyzer.analyze(text)]
    return " ".join(tokens)

# --- データの読み込み ---
@st.cache_data
def load_data(csv_file_path):
    try:
        df = pd.read_csv(csv_file_path)
        return df
    except FileNotFoundError:
        st.error(f"エラー: CSVファイル ({csv_file_path}) が見つかりません。")
        st.stop()
    except Exception as e:
        st.error(f"データの読み込み中に予期せぬエラーが発生しました: {e}")
        st.stop()

# --- TF-IDFモデル構築 (日本語対応) ---
@st.cache_resource
def build_tfidf_model(texts):
    # st.write("TF-IDFモデルを構築中...")
    
    # 1. Janomeで全テキストを「わかち書き」に変換
    tokenized_texts = [tokenize_japanese(text) for text in texts]

    # 2. わかち書きされたテキストを TfidfVectorizer に渡す
    vectorizer = TfidfVectorizer(
        max_features=5000,
        max_df=0.95,
        min_df=2
    )
    tfidf_matrix = vectorizer.fit_transform(tokenized_texts)
    
    # st.write("TF-IDFモデル構築完了。")
    return tfidf_matrix, vectorizer

# --- 埋め込みモデル (SentenceTransformer) ---
@st.cache_resource
def get_embedding_model():
    # st.write("埋め込みモデルをロード中...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    return model

@st.cache_resource
def build_embedding_model(texts, _model):
    # st.write("テキストのベクトル化を実行中...")
    embeddings = _model.encode(texts, show_progress_bar=True)
    return embeddings

# --- ★Gemini 2.5 Flash モデルの取得★ ---
def get_gemini_model():
    """
    Gemini 2.5 Flash モデルをロードする。
    """
    # 無料枠で使える最新モデル
    model = genai.GenerativeModel('gemini-2.5-flash')
    return model

# --- ハイブリッド検索 ---
def hybrid_search(query, tfidf_vectorizer, tfidf_matrix, embedding_model, embeddings, top_n=5):
    # 1. キーワード検索 (TF-IDF) - クエリもわかち書きする
    query_tokenized = tokenize_japanese(query)
    query_tfidf = tfidf_vectorizer.transform([query_tokenized])
    tfidf_scores = cosine_similarity(query_tfidf, tfidf_matrix).flatten()
    
    # 2. 意味検索 (SBERT)
    query_embedding = embedding_model.encode([query])
    semantic_scores = cosine_similarity(query_embedding, embeddings).flatten()
    
    # 3. スコア統合
    hybrid_scores = (0.5 * tfidf_scores) + (0.5 * semantic_scores)
    
    # 4. ソート
    top_indices = hybrid_scores.argsort()[::-1][:top_n]
    results = [(int(i), float(hybrid_scores[i])) for i in top_indices]
    return results

# --- 回答生成 (Gemini 2.5 Flash) ---
def respond_with_gemini(query, model, results, texts, top_n=3):
    # 検索結果からコンテキストを作成
    context_list = []
    for (index, score) in results[:top_n]:
        context_list.append(texts[index])
    context = "\n---\n".join(context_list)
    
    # プロンプト作成
    prompt = f"""
あなたは、ニュース記事について回答するAIアシスタントです。
以下の「参照記事」の情報**のみ**に基づいて、ユーザーの「質問」に回答してください。

# 制約条件:
- 参照記事に書かれていないことは回答しないでください。
- 参照記事に関連情報がない場合は、「ご質問に関連する記事が見つかりませんでした。」と正直に答えてください。

# 参照記事:
{context}

# 質問:
{query}
"""
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"申し訳ありません。エラーが発生しました: {e}"

# --- チャット履歴 ---
def init_chat_history():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "こんにちは。Gemini 2.5 Flash 搭載のニュースAIです。何か質問はありますか？"}
        ]

def display_chat_history():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# --- メイン処理 ---
st.title("RAG System (Gemini 2.5 Flash)")

# データロード & 検索モデル構築
csv_file_path = "yahoo_news_articles.csv"
df = load_data(csv_file_path)

if "text" in df.columns:
    texts = df["text"].fillna("").tolist()
else:
    st.error("エラー: 'text' 列がありません。")
    st.stop()

tfidf_matrix, tfidf_vectorizer = build_tfidf_model(texts)
embedding_model = get_embedding_model()
embeddings = build_embedding_model(texts, embedding_model)

init_chat_history()
display_chat_history()

# ユーザー入力
user_input = st.chat_input("質問を入力してください")

if user_input:
    # ユーザーの入力を表示
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 検索実行
    search_results = hybrid_search(
        user_input, 
        tfidf_vectorizer, 
        tfidf_matrix, 
        embedding_model, 
        embeddings, 
        top_n=5
    )
    
    # Gemini 2.5 Flash で回答生成
    # 毎回新鮮なモデルインスタンスを作成して呼び出す（キャッシュ競合回避のため）
    model = get_gemini_model()
    response_text = respond_with_gemini(
        user_input, 
        model, 
        search_results, 
        texts, 
        top_n=3
    )
    
    # 回答を表示
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    with st.chat_message("assistant"):
        st.markdown(response_text)