import streamlit as st
import pandas as pd
import sqlite3
import os
from datetime import date
from PIL import Image

# LlamaIndex (RAG) 関連のインポート
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.multi_modal_llms.gemini import GeminiMultiModal

# =========================================================
# 🔒 【安全対策】StreamlitのSecretsからAPIキーを安全に取得
# =========================================================
if "GEMINI_API_KEY" not in st.secrets:
    st.error("⚠️ `.streamlit/secrets.toml` ファイルに `GEMINI_API_KEY` が設定されていません。")
    st.stop()

GOOGLE_API_KEY = st.secrets["GEMINI_API_KEY"]
# =========================================================

# 環境変数へのセットとLlamaIndexの初期設定
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
Settings.llm = Gemini(model="models/gemini-2.5-flash", api_key=GOOGLE_API_KEY)
Settings.embed_model = GeminiEmbedding(model_name="models/text-embedding-004", api_key=GOOGLE_API_KEY)

# データベース初期化
conn = sqlite3.connect('advanced_health_data.db')
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS health_logs 
             (date TEXT, weight REAL, sleep REAL, 
              morning_meal TEXT, lunch_meal TEXT, dinner_meal TEXT, 
              morning_cal TEXT, lunch_cal TEXT, dinner_cal TEXT)''')
c.execute('''CREATE TABLE IF NOT EXISTS user_goals 
             (goal_type TEXT, target_weight REAL, deadline TEXT, height REAL)''')
c.execute('''CREATE TABLE IF NOT EXISTS ai_advices 
             (date TEXT, advice_text TEXT)''')
conn.commit()

# RAG（外部PDF読み込み）関数の定義
@st.cache_resource  
def load_rag_index():
    data_dir = "./data"
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        return None
    documents = SimpleDirectoryReader(data_dir).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index

query_engine = load_rag_index()

# ---- UI画面の構築 ----
st.set_page_config(page_title="AI健康管理アプリ", layout="wide")
st.title(" 🚀 ガチ開発：画像・文字両対応！AIカロリー計算＆RAG健康管理アプリ")

# 画面を2つのカラムに分割
left_col, right_col = st.columns([1, 1])

with left_col:
    # 目標設定エリア（サイドバー）
    st.sidebar.header("🎯 目標設定")
    goal_type = st.sidebar.selectbox("目的", ["減量（ダイエット）", "バルクアップ（筋肥大）", "健康維持"])
    height_cm = st.sidebar.number_input("あなたの身長 (cm)", min_value=100.0, max_value=250.0, value=170.0, step=0.1)
    target_weight = st.sidebar.number_input("目標体重 (kg)", min_value=30.0, max_value=150.0, value=65.0, step=0.1)
    deadline = st.sidebar.date_input("目標達成期日", value=date.today())

    if st.sidebar.button("目標を更新"):
        c.execute("DELETE FROM user_goals")  
        c.execute("INSERT INTO user_goals VALUES (?, ?, ?, ?)", (goal_type, target_weight, str(deadline), height_cm))
        conn.commit()
        st.sidebar.success("目標と身長を設定しました！")

    current_goal = pd.read_sql_query("SELECT * FROM user_goals", conn)

    # 今日の記録入力
    st.header("📋 今日の記録")
    selected_date = st.date_input("日付", date.today())
    weight = st.number_input("体重 (kg)", min_value=30.0, max_value=150.0, value=60.0, step=0.1)
    sleep = st.number_input("睡眠時間 (時間)", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
    
    st.header("🍳 食事内容の入力（写真または文字）")
    
    # 朝ご飯
    st.subheader("☀️ 朝ご飯")
    up_morning = st.file_uploader("📸 朝ご飯の写真をアップロード", type=["jpg", "jpeg", "png"], key="morning")
    img_morning_path = None
    if up_morning is not None:
        img = Image.open(up_morning)
        st.image(img, caption="選択された朝ご飯", width=180)
        img_morning_path = "temp_morning.png"
        img.save(img_morning_path)
    morning_meal = st.text_input("朝ご飯のメモ（写真がある場合は空欄でOK）", placeholder="例：パン、プロテイン", key="m_note")

    # 昼ごはん
    st.subheader("🕛 昼ごはん")
    up_lunch = st.file_uploader("📸 昼ごはんの写真をアップロード", type=["jpg", "jpeg", "png"], key="lunch")
    img_lunch_path = None
    if up_lunch is not None:
        img = Image.open(up_lunch)
        st.image(img, caption="選択された昼ごはん", width=180)
        img_lunch_path = "temp_lunch.png"
        img.save(img_lunch_path)
    lunch_meal = st.text_input("昼ごはんのメモ（写真がある場合は空欄でOK）", placeholder="例：から揚げ弁当", key="l_note")

    # 夜ごはん
    st.subheader("🌙 夜ごはん")
    up_dinner = st.file_uploader("📸 夜ごはんの写真をアップロード", type=["jpg", "jpeg", "png"], key="dinner")
    img_dinner_path = None
    if up_dinner is not None:
        img = Image.open(up_dinner)
        st.image(img, caption="選択された夜ごはん", width=180)
        img_dinner_path = "temp_dinner.png"
        img.save(img_dinner_path)
    dinner_meal = st.text_input("夜ごはんのメモ（写真がある場合は空欄でOK）", placeholder="例：焼き魚、白米", key="d_note")

    # データを保存するボタン
    if st.button("今日のデータをすべて保存", use_container_width=True):
        m_cal, l_cal, d_cal = "未計算", "未計算", "未計算"
        
        llm = Settings.llm
        mm_llm = GeminiMultiModal(model="models/gemini-2.5-flash", api_key=GOOGLE_API_KEY)
        
        with st.spinner("AIが食事を分析してカロリーを計算中..."):
            # --- 朝ご飯の解析 ---
            if img_morning_path:
                res = mm_llm.complete(
                    prompt="この食べ物の料理名と大体の推定カロリー（kcal）を「料理名: 〇〇 kcal」の形で1行で教えてください。",
                    image_documents=SimpleDirectoryReader(input_files=[img_morning_path]).load_data()
                )
                m_cal = res.text.strip()
                if not morning_meal:
                    morning_meal = m_cal
            elif morning_meal:
                res = llm.complete(f"「{morning_meal}」の概算合計カロリーを「〇〇 kcal」の形式で数値だけ1行で教えてください。")
                m_cal = res.text.strip()

            # --- 昼ごはんの解析 ---
            if img_lunch_path:
                res = mm_llm.complete(
                    prompt="この食べ物の料理名と大体の推定カロリー（kcal）を「料理名: 〇〇 kcal」の形で1行で教えてください。",
                    image_documents=SimpleDirectoryReader(input_files=[img_lunch_path]).load_data()
                )
                l_cal = res.text.strip()
                if not lunch_meal:
                    lunch_meal = l_cal
            elif lunch_meal:
                res = llm.complete(f"「{lunch_meal}」の概算合計カロリーを「〇〇 kcal」の形式で数値だけ1行で教えてください。")
                l_cal = res.text.strip()

            # --- 夜ごはんの解析 ---
            if img_dinner_path:
                res = mm_llm.complete(
                    prompt="この食べ物の料理名と大体の推定カロリー（kcal）を「料理名: 〇〇 kcal」の形で1行で教えてください。",
                    image_documents=SimpleDirectoryReader(input_files=[img_dinner_path]).load_data()
                )
                d_cal = res.text.strip()
                if not dinner_meal:
                    dinner_meal = d_cal
            elif dinner_meal:
                res = llm.complete(f"「{dinner_meal}」の概算合計カロリーを「〇〇 kcal」の形式で数値だけ1行で教えてください。")
                d_cal = res.text.strip()
                
        st.info(f"💡 AIのカロリー推定結果 ➡️ 朝: {m_cal} | 昼: {l_cal} | 夜: {d_cal}")
        
        c.execute("INSERT INTO health_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", 
                  (str(selected_date), weight, sleep, morning_meal, lunch_meal, dinner_meal, m_cal, l_cal, d_cal))
        conn.commit()
        st.success("すべての食事データとカロリー計算結果を保存しました！")

    # BMIの計算と表示エリア
    df_logs = pd.read_sql_query("SELECT * FROM health_logs ORDER BY date DESC LIMIT 7", conn)
    if not current_goal.empty and not df_logs.empty:
        st.header("🔢 BMIステータス")
        user_height_m = current_goal.iloc[0]['height'] / 100.0
        current_weight = df_logs.iloc[0]['weight']
        goal_weight = current_goal.iloc[0]['target_weight']
        
        current_bmi = current_weight / (user_height_m ** 2)
        target_bmi = goal_weight / (user_height_m ** 2)
        
        bmi_col1, bmi_col2 = st.columns(2)
        with bmi_col1:
            st.metric(label="現在のBMI", value=f"{current_bmi:.1f}")
        with bmi_col2:
            st.metric(label="目標のBMI", value=f"{target_bmi:.1f}")

    # データの可視化
    st.header("📈 履歴と推移")
    if not df_logs.empty:
        df_sorted = df_logs.sort_values('date')
        st.line_chart(df_sorted.set_index('date')[['weight', 'sleep']])
        st.dataframe(df_logs)

with right_col:
    st.header("💡 AI専属トレーナーのアドバイス窓口")
    
    if not df_logs.empty and not current_goal.empty:
        if st.button("🔥 1日の食事データをもとにAIに相談する", use_container_width=True):
            with st.spinner("専門文献と全食事データを読み込み、分析中..."):
                latest_weight = df_logs.iloc[0]['weight']
                logs_str = df_logs.to_string(index=False)
                goal_str = current_goal.to_string(index=False)
                
                prompt = f"""
                ユーザーの目標と身体データ：{goal_str}
                直近の健康データ（morning_cal, lunch_cal, dinner_cal欄に画像または文字から自動計算したカロリーがあります）：{logs_str}
                現在のBMI: {current_bmi:.1f}, 目標のBMI: {target_bmi:.1f}
                
                タスク：
                1. 目標体重（{goal_weight}kg）と最新の体重（{latest_weight}kg）のギャップ、BMIについて明確に計算・判定してください。
                2. 朝食・昼食・夕食それぞれのメニューと自動計算されたカロリーをふまえ、1日の総合的な食事バランス（カロリーの過不足や栄養の偏り）が目標（減量やバルクアップ）に対して適切かどうかを評価してください。画像解析結果がある場合は、その料理構成にも言及してください。
                3. 提供された専門知識（RAG）をベースに、明日からの具体的な食事改善アドバイスとアクションプランを提案してください。
                """
                
                if query_engine:
                    response = query_engine.as_query_engine().query(prompt)
                    advice_result = response.response
                else:
                    llm = Settings.llm
                    response = llm.complete(prompt)
                    advice_result = response.text
                
                today_str = str(date.today())
                c.execute("INSERT INTO ai_advices VALUES (?, ?)", (today_str, advice_result))
                conn.commit()
        
        # 最新のアドバイス履歴を表示
        df_advices = pd.read_sql_query("SELECT * FROM ai_advices ORDER BY rowid DESC LIMIT 3", conn)
        if not df_advices.empty:
            st.subheader("📋 アドバイス履歴（最新3件）")
            for index, row in df_advices.iterrows():
                with st.expander(f"📅 {row['date']} のアドバイス"):
                    st.info(row['advice_text'])
        else:
            st.info("上のボタンを押すと、ここにAIからのアドバイスが綺麗に表示されます！")
            
    else:
        st.info("※左側で「目標設定」を行い、少なくとも1件以上の「今日の記録」を保存すると、AIアドバイスのロックが解除されます。")

conn.close()