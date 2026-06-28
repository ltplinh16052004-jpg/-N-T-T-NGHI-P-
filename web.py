import streamlit as st
import torch
import numpy as np
import pandas as pd
import os
import re
import io
import unicodedata
import emoji
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from transformers import AutoTokenizer, AutoModelForSequenceClassification

try:
    from underthesea import word_tokenize
except ImportError:
    st.error("⚠️ Lỗi: Thiếu thư viện underthesea. Gõ lệnh: pip install underthesea")
    st.stop()

# ==========================================
# 1. CẤU HÌNH & DATABASE FILES
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "KetQua_KhoaLuan", "content", "phobert_best")
CLASSES = {0: "Bình thường", 1: "Có dấu hiệu nguy cơ"}
MAX_LEN = 256

DB_AI_HISTORY = os.path.join(BASE_DIR, "db_ai_history.csv")
DB_MOOD_DIARY = os.path.join(BASE_DIR, "db_mood_diary.csv")

NEGATIVE_KEYWORDS = [
    # Gốc của bạn
    "buồn", "chán", "mệt mỏi", "áp lực", "tuyệt vọng", "chết", "vô dụng", 
    "khóc", "mất ngủ", "stress", "trầm cảm", "bất lực", "đau đớn", "tồi tệ", "kiệt sức",
    # Mở rộng - Tâm trạng
    "tủi thân", "u sầu", "bi quan", "bế tắc", "tuyệt lộ", "cô đơn", "lạc lõng", "trống rỗng",
    "vô nghĩa", "chênh vênh", "mông lung", "lo âu", "bất an", "sợ hãi", "hoảng loạn",
    # Mở rộng - Học tập/Công việc
    "quá tải", "ngộp", "đuối sức", "sa sút", "thất bại", "kém cỏi", "thua kém", "nợ môn",
    "rớt môn", "deadline", "áp lực gia đình", "kỳ vọng", "dồn nén", "lao lực",
    # Mở rộng - Hành động/Trạng thái lý tính
    "buông xuôi", "bỏ cuộc", "từ bỏ", "giải thoát", "hành hạ", "dằn vặt", "tự trách",
    "nhịn ăn", "thức trắng", "suy nhược", "uể oải", "đờ đẫn", "rệu rã",
    # Mở rộng - Từ lóng/Ngôn ngữ trẻ
    "suy", "sầu", "trầm cảm", "oải", "kiệt quệ", "toxic", "nát", "tàn tạ"
]
EMOTICON_DICT = {
    # Nhóm Tiêu cực & Buồn (Cần thiết cho phát hiện stress)
    ":(": "buồn", ":'(": "khóc", "v_v": "thất vọng", "-_-": "mệt mỏi", "T_T": "khóc",
    "T.T": "khóc", ":<": "buồn", "B-)": "thất vọng", ":[[": "rất buồn", ":-(": "buồn",
    "D:": "kinh hoàng", "._.": "lo lắng", "u_u": "buồn ngủ", "TAT": "khóc lớn",
    "p_p": "khóc", ";_;": "khóc", ">. <": "khó chịu", "huhu": "khóc",

    # Nhóm Căng thẳng & Áp lực
    "@@": "chóng mặt", "O_O": "sốc", "O.O": "ngạc nhiên", "-v-": "mệt",
    "X_X": "kiệt sức", "x_x": "chết", "=.=": "khó chịu", ">=<": "áp lực",
    "=_=": "mệt mỏi", ":L": "bế tắc", "(-_-)": "chán nản",

    # Nhóm Tích cực & Vui vẻ (Để đối soát)
    ":))": "vui", ":D": "vui", "<3": "yêu", ":3": "dễ thương", "^^": "vui",
    "^.^": "vui", ":P": "trêu đùa", "xd": "cười", "XD": "vui", "=))": "cười lớn",
    "O:)": "thiên thần", ";)": "nháy mắt", "*-*": "thích thú", "8-)": "vui",

    # Nhóm Thái độ khác
    ":O": "ngạc nhiên", ":|": "vô cảm", ":/": "phân vân", ":\\": "không hài lòng",
    "-_-#": "tức giận", "v": "thắng lợi", "'-'": "bình thường", "._.": "ngơ ngác"
}

# Từ điển dịch nhanh các Emoji "nhạy cảm" với trầm cảm sang tiếng Việt
EMOJI_VI_MAP = {
    "loudly_crying_face": "khóc lớn",
    "pensive_face": "buồn bã",
    "broken_heart": "tổn thương",
    "crying_face": "khóc",
    "weary_face": "mệt mỏi",
    "disappointed_face": "thất vọng",
    "expressionless_face": "trống rỗng",
    "skull": "chết",
    "fearful_face": "lo sợ"
}

TEENCODE_DICT = {
    # Phủ định & Nghi vấn
    "ko": "không", "k": "không", "kh": "không", "khong": "không", "kg": "không","khum":"không","hong":"không",
    "chưa": "chua", "dc": "được", "đc": "được", "đk": "được", "dk": "được",
    "hok": "không", "ko bit": "không biết", "kbt": "không biết", "ko bt": "không biết","j":"gì",
    "lmj":"làm gì",
    
    # Thời gian & Trạng thái
    "hnay": "hôm nay", "hni": "hôm nay", "hom nay": "hôm nay",
    "tối": "toi", "trc": "trước", "sau": "sau", "đag": "đang", "dag": "đang",
    "wa": "quá", "quá": "qua", "r": "rồi", "rùi": "rồi", "gồi": "rồi",
    
    # Đại từ & Quan hệ
    "m": "mình", "t": "tao", "tớ": "to", "cậu": "cau", "ng": "người", "ngta": "người ta",
    "mn": "mọi người", "ae": "anh em", "ny": "người yêu", "cr": "crush", "gđ": "gia đình",
    
    # Cảm xúc & Hành động (Quan trọng cho Stress Code)
    "mún": "muốn", "iu": "yêu", "ghét": "ghet", "thik": "thích", "thix": "thích",
    "stress": "căng thẳng", "áp lực": "ap luc", "mệt": "met", "mỏi": "moi",
    "nản": "chán nản", "bế tắc": "be tac", "huhu": "khóc", "haiza": "thở dài",
    "chán": "chan", "tệ": "te", "đau": "dau",
    
    # Học tập & Đời sống (Ngữ cảnh sinh viên)
    "sv": "sinh viên", "đh": "đại học", "trg": "trường", "lớp": "lop",
    "bt": "bài tập", "thi": "thi", "đồ án": "do an", "kl": "khóa luận",
    "nợ môn": "no mon", "rớt môn": "rot mon", "đm": "chửi thề", "vcl": "rất",
    "vđ": "vấn đề", "ktra": "kiểm tra", "đki": "đăng ký",
    
    # Viết tắt phổ biến khác
    "nhiều": "nhìu", "nhìu": "nhiều", "biết": "bit", "bít": "biết",
    "chuyện": "chuyen", "cty": "công ty", "đt": "điện thoại", "cmt": "bình luận"
}
# ==========================================
# 2. MODULE TIỀN XỬ LÝ NLP - ĐÃ SỬA LỖI EMOJI
# ==========================================

def clean_unicode_deep(text):
    text = unicodedata.normalize("NFKC", str(text))
    # Loại bỏ t.r.ầ.m c.ả.m -> trầm cảm
    text = re.sub(r'(?<=[a-zA-Zà-ỹÀ-Ỹ])[\.\-\_](?=[a-zA-Zà-ỹÀ-Ỹ])', '', text)
    text = re.sub(r'[\u200B-\u200F\uFEFF\u2060\u00AD]', '', text)
    return text

def process_text_full(text: str):
    if not text or text.strip() == "": return {"cleaned": "", "features": {}}
    features = {}
    
    text = clean_unicode_deep(text)
    
    # Xử lý Kéo dài (waaaa -> wa)
    pattern_elo = r'([a-zA-Zà-ỹÀ-Ỹ])\1{2,}'
    features["elongation_count"] = len(re.findall(pattern_elo, text))
    text = re.sub(pattern_elo, r'\1', text)
    
    # Xử lý Emoticons
    for emo, mean in EMOTICON_DICT.items():
        text = text.replace(emo, f" {mean} ")
    
    # --- SỬA LỖI: Dùng 'en' thay vì 'vi' để tránh NotImplementedError ---
    text_emoji_raw = emoji.demojize(text, delimiters=(":", ":"))
    # Trích xuất tên emoji và dịch sang tiếng Việt nếu có trong map
    for en_tag, vi_tag in EMOJI_VI_MAP.items():
        text_emoji_raw = text_emoji_raw.replace(f":{en_tag}:", f" {vi_tag} ")
    
    # Xóa các dấu : còn lại của các emoji khác và gạch dưới
    text = text_emoji_raw.replace(":", " ").replace("_", " ")
    features["emoji_count"] = emoji.emoji_count(text)
    
    # Teencode
    words = text.split()
    features["teencode_count"] = sum(1 for w in words if w.lower() in TEENCODE_DICT)
    text = " ".join([TEENCODE_DICT.get(w.lower(), w) for w in words])
    
    # Phủ định
    pattern_neg = r'\b(không|chả|chẳng|chưa)\s+(\w+)\b'
    features["negation_count"] = len(re.findall(pattern_neg, text))
    text = re.sub(pattern_neg, r'\1_\2', text)
    
    # Tách từ
    try:
        segmented = word_tokenize(text, format="text")
        features["compound_count"] = segmented.count("_")
        text = segmented
    except: features["compound_count"] = 0
        
    return {"cleaned": re.sub(r"\s+", " ", text).lower().strip(), "features": features}

# ==========================================
# 3. QUẢN LÝ DỮ LIỆU & AI MODEL
# ==========================================
def clean_up_data(db_path, date_column):
    if not os.path.exists(db_path): return
    try:
        df = pd.read_csv(db_path)
        if df.empty: return
        df['Temp_Date'] = pd.to_datetime(df[date_column], errors='coerce')
        seven_days_ago = datetime.now() - timedelta(days=7)
        df = df[df['Temp_Date'] >= seven_days_ago]
        if len(df) > 10: df = df.tail(10)
        df.drop(columns=['Temp_Date']).to_csv(db_path, index=False, encoding='utf-8-sig')
    except: pass

def save_ai_history(text, prediction, risk_prob):
    new_data = pd.DataFrame([{"Thời gian": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Văn bản gốc": text, "Nhãn dự đoán": prediction, "Độ rủi ro (%)": round(risk_prob * 100, 2)}])
    if not os.path.exists(DB_AI_HISTORY): new_data.to_csv(DB_AI_HISTORY, index=False, encoding='utf-8-sig')
    else: new_data.to_csv(DB_AI_HISTORY, mode='a', header=False, index=False, encoding='utf-8-sig')
    clean_up_data(DB_AI_HISTORY, "Thời gian")

def save_mood_diary(date_str, mood_text, stress_level):
    new_data = pd.DataFrame([{"Ngày": date_str, "Nhật ký": mood_text, "Chỉ số Căng thẳng": stress_level}])
    if not os.path.exists(DB_MOOD_DIARY): new_data.to_csv(DB_MOOD_DIARY, index=False, encoding='utf-8-sig')
    else: new_data.to_csv(DB_MOOD_DIARY, mode='a', header=False, index=False, encoding='utf-8-sig')
    clean_up_data(DB_MOOD_DIARY, "Ngày")

@st.cache_resource
def load_ai_model():
    if not os.path.exists(MODEL_PATH): return None, None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        return tokenizer, model, device
    except: return None, None, None

def plot_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=probability * 100,
        number={'suffix': "%", 'font': {'size': 36}},
        title={'text': "Chỉ số Rủi ro", 'font': {'size': 20}},
        gauge={'axis': {'range': [None, 100]},
               'steps': [{'range': [0, 40], 'color': "#2ECA8B"},
                         {'range': [40, 75], 'color': "#FFB347"},
                         {'range': [75, 100], 'color': "#FF6961"}],
               'threshold': {'line': {'color': "#333333", 'width': 3}, 'thickness': 0.75, 'value': probability * 100}}
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def highlight_words(text):
    for word in NEGATIVE_KEYWORDS:
        text = re.sub(fr'(?i)\b({word})\b', r'<span style="background-color: #FEE2E2; color: #991B1B; padding: 2px 4px; border-radius: 4px; font-weight: 600; border: 1px solid #FCA5A5;">\1</span>', text)
    return text

# ==========================================
# 4. GIAO DIỆN CHÍNH (UI CỠ CHỮ TO)
# ==========================================
def main():
    st.set_page_config(page_title="ViDepressionGuard Pro", page_icon="🔬", layout="wide")
    
    st.markdown("""
        <style>
            html, body, [class*="st-"] { font-size: 20px !important; }
            .stTextArea textarea { font-size: 20px !important; }
            .stMarkdown p, .stMarkdown li { font-size: 20px !important; }
            [data-baseweb="tab"] div { font-size: 20px !important; font-weight: bold; }
            button p { font-size: 20px !important; font-weight: bold !important; }
            .stMetric div { font-size: 30px !important; font-weight: bold !important; }
        </style>
    """, unsafe_allow_html=True)

    tokenizer, model, device = load_ai_model()

    st.sidebar.title("🧭 Điều hướng")
    menu = st.sidebar.radio("Chọn phân hệ:", ["🏠 Phân tích văn bản", "📊 Dashboard Thống kê", "📅 Nhật ký Tâm trạng", "📋 Thang đo Y khoa"])

    if not model and menu == "🏠 Phân tích văn bản":
        st.error(f"❌ Không tìm thấy model tại: {MODEL_PATH}"); st.stop()

    # --- MENU 1: PHÂN TÍCH AI ---
    if menu == "🏠 Phân tích văn bản":
        st.title("🔬 Sàng lọc Dấu hiệu Tâm lý")
        t_single, t_batch = st.tabs(["📝 Phân tích Đơn", "📂 Phân tích Dataset (Excel/CSV)"])
        
        with t_single:
            c1, c2 = st.columns([1.2, 1])
            with c1:
                input_text = st.text_area("Nhập tâm sự, nhật ký:", height=180, placeholder="Ví dụ: Dạo này mình thấy mệt mỏi waaaa :( chả mún làm gì...")
                if st.button("🚀 Phân tích & Lưu", type="primary", use_container_width=True):
                    if input_text.strip():
                        with st.spinner("Đang xử lý..."):
                            res = process_text_full(input_text)
                            ct = res["cleaned"]
                            inputs = tokenizer(ct, return_tensors="pt", truncation=True, max_length=256, padding="max_length").to(device)
                            with torch.no_grad():
                                probs = torch.softmax(model(**inputs).logits, dim=1).cpu().numpy()[0]
                            pred_idx, risk_p = np.argmax(probs), probs[1]
                            save_ai_history(input_text, CLASSES[pred_idx], risk_p)
                            st.session_state['last_res'] = (pred_idx, risk_p, res["features"], ct, input_text)
                    else: st.warning("Vui lòng nhập văn bản.")
            with c2:
                if 'last_res' in st.session_state:
                    p_idx, r_p, f, clean_t, orig_t = st.session_state['last_res']
                    st.plotly_chart(plot_gauge(r_p), use_container_width=True)
                    if p_idx == 1: st.error(f"⚠️ Đánh giá: {CLASSES[p_idx]}")
                    else: st.success(f"✅ Đánh giá: {CLASSES[p_idx]}")
                    
                    st.markdown("### ⚙️ Thống kê NLP")
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("Emoji", f.get("emoji_count", 0))
                    mc2.metric("Teencode", f.get("teencode_count", 0))
                    mc3.metric("Phủ định", f.get("negation_count", 0))
            if 'last_res' in st.session_state:
                st.markdown("---")
                st.markdown("### 🔍 Phân tích diễn giải")
                st.markdown(highlight_words(orig_t), unsafe_allow_html=True)
                with st.expander("🛠️ Xem luồng văn bản sạch"): st.code(clean_t)

        with t_batch:
            up_f = st.file_uploader("Tải lên file", type=['csv', 'xlsx'])
            if up_f:
                df = pd.read_csv(up_f) if up_f.name.endswith('csv') else pd.read_excel(up_f)
                col_t = st.selectbox("Cột chứa text:", df.columns)
                if st.button("Xử lý hàng loạt"):
                    results = []
                    for t in df[col_t]:
                        if pd.isna(t): results.append("Bỏ qua"); continue
                        ct = process_text_full(str(t))["cleaned"]
                        inp = tokenizer(ct, return_tensors="pt", truncation=True, max_length=256, padding="max_length").to(device)
                        with torch.no_grad(): p = np.argmax(torch.softmax(model(**inp).logits, dim=1).cpu().numpy()[0])
                        results.append(CLASSES[p])
                    df['AI_DuDoan'] = results
                    st.success("✅ Đã xử lý xong!")
                    buf = io.BytesIO()
                    with pd.ExcelWriter(buf, engine='openpyxl') as wr: df.to_excel(wr, index=False)
                    st.download_button("📥 Tải kết quả (.xlsx)", data=buf.getvalue(), file_name="KetQua.xlsx", use_container_width=True)

# ==========================================
# ==========================================
# ==========================================
    # MENU 2: BÁO CÁO TỪ DỮ LIỆU THỰC (BẢN CHUẨN 100%)
    # ==========================================
    elif menu == "📊 Dashboard Thống kê":
        st.title("📊 Báo cáo Thống kê Thực tế")
        
        # 1. Ép xóa cache mỗi lần click vào menu
        st.cache_data.clear()

        if os.path.exists(DB_AI_HISTORY):
            # 2. Đọc file CSV
            df_history = pd.read_csv(DB_AI_HISTORY)
            
            if df_history.empty:
                st.info("Chưa có dữ liệu phân tích.")
            else:
                # 3. CHUẨN HÓA & ĐẾM THỦ CÔNG (Đảm bảo độ chính xác tuyệt đối)
                # Lấy danh sách nhãn, bỏ dòng trống, đưa về chữ thường
                temp_labels = df_history['Nhãn dự đoán'].dropna().astype(str).str.lower()
                
                # Đếm trực tiếp từ danh sách vừa lấy
                n_nguy_co = temp_labels.str.contains("nguy cơ").sum()
                n_binh_thuong = temp_labels.str.contains("bình thường").sum()
                
                # --- DÒNG CHECK NHANH (Bạn có thể xóa sau khi thấy nó đúng) ---
                # st.write(f"DEBUG: Tìm thấy {n_nguy_co} Nguy cơ và {n_binh_thuong} Bình thường")

                # 4. TẠO DATAFRAME ĐỂ VẼ (Không dùng trung gian)
                plot_df = pd.DataFrame({
                    "Trạng thái": ["Có dấu hiệu nguy cơ", "Bình thường"],
                    "Số lượng": [int(n_nguy_co), int(n_binh_thuong)]
                })
                # Chỉ lấy những gì có số lượng > 0
                plot_df = plot_df[plot_df['Số lượng'] > 0]

                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("1. Tỷ lệ Rủi ro (%)")
                    if not plot_df.empty:
                        fig1 = px.pie(
                            plot_df, 
                            values='Số lượng', 
                            names='Trạng thái', 
                            hole=0.4,
                            color='Trạng thái',
                            color_discrete_map={"Bình thường": "#2ECA8B", "Có dấu hiệu nguy cơ": "#FF6961"}
                        )
                        # ÉP HIỆN CON SỐ THỰC TẾ TRÊN BIỂU ĐỒ (Ví dụ: 6)
                        fig1.update_traces(textinfo='value+percent', textfont_size=22)
                        st.plotly_chart(fig1, use_container_width=True)
                    else:
                        st.warning("Không thể phân loại dữ liệu.")
                    
                with c2:
                    st.subheader("2. Phân tích Từ khóa")
                    all_text = " ".join(df_history['Văn bản gốc'].dropna().astype(str).str.lower())
                    wc = {w: all_text.count(w) for w in NEGATIVE_KEYWORDS if all_text.count(w) > 0}
                    if wc:
                        df_wc = pd.DataFrame(list(wc.items()), columns=['Từ', 'Lần']).sort_values('Lần')
                        fig2 = px.bar(df_wc, x='Lần', y='Từ', orientation='h', color_discrete_sequence=['#3182ce'])
                        fig2.update_layout(xaxis=dict(dtick=1)) # Ép trục X hiện 1, 2, 3...
                        st.plotly_chart(fig2, use_container_width=True)
                    else:
                        st.info("Chưa phát hiện từ khóa rủi ro.")

                st.divider()
                st.subheader(f"3. Lịch sử chi tiết ({len(df_history)} bản ghi)")
                # Hiện câu mới nhất lên đầu bảng
                st.dataframe(df_history.sort_index(ascending=False), use_container_width=True)
        else:
            st.info("📂 Hệ mình chưa có file dữ liệu.")
    # ==========================================
    # MENU 3: NHẬT KÝ TÂM TRẠNG
    # ==========================================
    elif menu == "📅 Nhật ký Tâm trạng":
        st.title("📅 Nhật ký Biến thiên Tâm trạng")
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Ghi chép hôm nay")
            mood_date = st.date_input("Ngày:")
            mood_text = st.text_area("Bạn cảm thấy thế nào?")
            stress_level = st.slider("Tự đánh giá mức độ Stress (%)", 0, 100, 50)
            
            if st.button("Lưu dữ liệu", type="primary"):
                save_mood_diary(str(mood_date), mood_text, stress_level)
                st.success("✅ Đã lưu. Dữ liệu sẽ tự động dọn dẹp sau 7 ngày hoặc nếu vượt quá 10 bản ghi.")
                
        with col2:
            st.subheader("📈 Xu hướng tâm lý thực tế")
            if os.path.exists(DB_MOOD_DIARY):
                df_mood = pd.read_csv(DB_MOOD_DIARY)
                if not df_mood.empty:
                    df_trend = df_mood.groupby('Ngày')['Chỉ số Căng thẳng'].mean().reset_index()
                    fig3 = px.line(df_trend, x="Ngày", y="Chỉ số Căng thẳng", markers=True, range_y=[0, 100])
                    st.plotly_chart(fig3, use_container_width=True)
                else:
                    st.info("Dữ liệu nhật ký trống.")
            else:
                st.info("Chưa có dữ liệu nhật ký để vẽ biểu đồ.")

    # ==========================================
    # MENU 4: TRẮC NGHIỆM TÂM LÝ
    # ==========================================
    elif menu == "📋 Thang đo Y khoa": 
        st.title("📋 Các Thang đo Đánh giá Tâm lý Lâm sàng")
        st.info("💡 Các bài trắc nghiệm dưới đây được sử dụng rộng rãi trong y khoa để sàng lọc mức độ rủi ro. Hãy chọn đáp án mô tả đúng nhất tình trạng của bạn.")
        
        tab_phq9, tab_dass21 = st.tabs(["Thang đo PHQ-9", "Thang đo DASS-21 (Về Trầm cảm)"])
        
        with tab_phq9:
            st.markdown("### 📋 Thang đo PHQ-9")
            st.markdown("*Trong **2 tuần** qua, bạn bị làm phiền bởi các vấn đề sau đây với tần suất như thế nào?*")
            
            options_phq9 = {"Không bao giờ": 0, "Vài ngày": 1, "Hơn một nửa số ngày": 2, "Gần như mỗi ngày": 3}
            questions_phq9 = [
                "1. Ít hứng thú hoặc niềm vui trong việc làm mọi thứ?",
                "2. Cảm thấy chán nản, buồn bã hoặc tuyệt vọng?",
                "3. Khó vào giấc ngủ, ngủ không sâu hoặc ngủ quá nhiều?",
                "4. Cảm thấy mệt mỏi hoặc có rất ít năng lượng?",
                "5. Ăn không ngon miệng hoặc ăn quá nhiều?",
                "6. Cảm thấy tồi tệ về bản thân - thấy mình là kẻ thất bại hoặc làm gia đình thất vọng?",
                "7. Khó tập trung vào mọi việc, chẳng hạn như đọc báo hoặc xem TV?",
                "8. Di chuyển/nói chuyện chậm chạp, hoặc bồn chồn, đứng ngồi không yên?",
                "9. Có suy nghĩ rằng bạn thà chết đi cho xong, hoặc muốn tự làm đau bản thân?"
            ]
            
            scores_phq9 = []
            for q in questions_phq9:
                ans = st.radio(q, list(options_phq9.keys()), horizontal=True, key=f"phq9_{q[:2]}")
                scores_phq9.append(options_phq9[ans])
                
            if st.button("Hiển thị Kết quả PHQ-9", type="primary"):
                total_phq9 = sum(scores_phq9)
                st.divider()
                st.subheader(f"Điểm PHQ-9 của bạn: {total_phq9}/27")
                
                if total_phq9 <= 4:
                    st.success("🟢 **Đánh giá:** Sức khỏe tâm lý ổn định. Không có dấu hiệu trầm cảm.")
                elif total_phq9 <= 9:
                    st.info("🟡 **Đánh giá:** Trầm cảm mức độ nhẹ. Hãy dành thời gian nghỉ ngơi.")
                elif total_phq9 <= 14:
                    st.warning("🟠 **Đánh giá:** Trầm cảm mức độ vừa. Khuyến nghị tư vấn tâm lý.")
                elif total_phq9 <= 19:
                    st.error("🔴 **Đánh giá:** Trầm cảm mức độ nặng. Bạn nên sớm tìm gặp bác sĩ tâm lý.")
                else:
                    st.error("🚨 **Đánh giá:** Trầm cảm mức độ rất nặng. Rất mong bạn lập tức liên hệ với chuyên gia y tế.")

        with tab_dass21:
            st.markdown("### 📋 Thang đo DASS-21 (Trầm cảm)")
            st.markdown("*Hãy đọc mỗi câu và chọn mức độ phù hợp nhất với bạn trong **1 tuần** qua. Không có câu trả lời đúng hay sai.*")
            
            options_dass21 = {
                "Không đúng với tôi chút nào": 0, 
                "Đúng với tôi một phần / Thỉnh thoảng": 1, 
                "Đúng với tôi phần nhiều / Phần lớn thời gian": 2, 
                "Hoàn toàn đúng với tôi / Hầu hết mọi lúc": 3
            }
            questions_dass21 = [
                "1. Tôi cảm thấy mình khó có thể thấy vui vẻ hoặc tích cực.",
                "2. Tôi thấy khó chủ động bắt đầu làm việc hay học tập.",
                "3. Tôi cảm thấy không có gì đáng để mong đợi.",
                "4. Tôi cảm thấy tâm trạng xuống thấp và khó phục hồi.",
                "5. Tôi thấy mình không còn hứng thú tham gia vào những việc xung quanh.",
                "6. Tôi cảm thấy bản thân có ít giá trị.",
                "7. Tôi có cảm giác cuộc sống thiếu ý nghĩa."
            ]
            
            scores_dass21 = []
            for q in questions_dass21:
                ans = st.radio(q, list(options_dass21.keys()), horizontal=True, key=f"dass21_{q[:2]}")
                scores_dass21.append(options_dass21[ans])
                
            if st.button("Hiển thị Kết quả DASS-21", type="primary"):
                total_dass21 = sum(scores_dass21)
                st.divider()
                st.subheader(f"Điểm Trầm cảm DASS-21 của bạn: {total_dass21}/21")
                
                if total_dass21 <= 4:
                    st.success("🟢 **Đánh giá:** Bình thường. Không có dấu hiệu trầm cảm đáng kể.")
                elif total_dass21 <= 6:
                    st.info("🟡 **Đánh giá:** Trầm cảm mức độ nhẹ.")
                elif total_dass21 <= 10:
                    st.warning("🟠 **Đánh giá:** Trầm cảm mức độ vừa.")
                elif total_dass21 <= 13:
                    st.error("🔴 **Đánh giá:** Trầm cảm mức độ nặng.")
                else:
                    st.error("🚨 **Đánh giá:** Trầm cảm mức độ rất nặng.")

        st.divider()
        st.markdown("### 🆘 Đường dây nóng hỗ trợ tâm lý")
        st.write("Nếu bạn hoặc người thân đang trải qua khủng hoảng tâm lý, xin đừng chịu đựng một mình. Hãy liên hệ ngay:")
        st.info("📞📞 Viện Sức khỏe Tâm thần (Bệnh viện Bạch Mai): **0243 852 2087**")

if __name__ == "__main__":
    main()
    
######################################################################3 
### nhập để chạy ứng dụng nhé! streamlit run web.py 
