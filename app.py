import streamlit as st
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="مترجم اللهجة الأردنية",
    page_icon="🇯🇴",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@300;400;500;700&display=swap');

* { font-family: 'Tajawal', sans-serif; }

body { background-color: #0f1117; }

.main { background-color: #0f1117; }

h1 {
    text-align: center;
    color: #f5c842;
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}

.subtitle {
    text-align: center;
    color: #888;
    font-size: 1rem;
    margin-bottom: 2rem;
}

.result-box {
    background: linear-gradient(135deg, #1a1f2e, #1e2535);
    border: 1px solid #f5c842;
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1rem;
    direction: rtl;
    text-align: right;
    font-size: 1.2rem;
    color: #f0f0f0;
    line-height: 1.8;
}

.label {
    color: #f5c842;
    font-size: 0.85rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
    direction: rtl;
    text-align: right;
}

.stTextArea textarea {
    direction: rtl;
    text-align: right;
    font-family: 'Tajawal', sans-serif;
    font-size: 1.1rem;
    background-color: #1a1f2e;
    color: #f0f0f0;
    border: 1px solid #333;
    border-radius: 8px;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #f5c842, #e6a817);
    color: #0f1117;
    font-family: 'Tajawal', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    cursor: pointer;
    transition: all 0.2s;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(245, 200, 66, 0.4);
}

.stats-row {
    display: flex;
    justify-content: center;
    gap: 2rem;
    margin: 1rem 0;
    direction: rtl;
}

.stat-item {
    text-align: center;
    color: #888;
    font-size: 0.85rem;
}

.stat-value {
    color: #f5c842;
    font-size: 1.3rem;
    font-weight: 700;
}

.divider {
    border: none;
    border-top: 1px solid #222;
    margin: 1.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────
MODEL_DIR = './jordanian_to_fusha_model'  # ← غيّر المسار إذا مختلف

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        src_lang="apc_Arab",
        tgt_lang="arb_Arab"
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    return tokenizer, model, device


def clean_arabic_text(text):
    if not isinstance(text, str):
        return ''
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = text.replace('"', '').replace("'", '')
    text = text.replace('«', '').replace('»', '')
    text = re.sub(r'[\u200b-\u200f\u202a-\u202e]', '', text)
    text = re.sub(r'\u0640+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def translate(text, tokenizer, model, device, num_beams=4):
    clean  = clean_arabic_text(text)
    inputs = tokenizer(
        clean,
        return_tensors='pt',
        max_length=96,
        truncation=True
    ).to(device)

    target_lang_id = tokenizer.convert_tokens_to_ids('arb_Arab')

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=target_lang_id,
            max_length=128,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ── UI ────────────────────────────────────────────────────────
st.markdown("<h1>🇯🇴 مترجم اللهجة الأردنية</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">ترجمة اللهجة الأردنية العامية إلى العربية الفصحى</p>', unsafe_allow_html=True)

# Load model with spinner
with st.spinner('جاري تحميل الموديل...'):
    try:
        tokenizer, model, device = load_model()
        st.success(f"✅ الموديل جاهز | {'GPU 🚀' if torch.cuda.is_available() else 'CPU'}")
    except Exception as e:
        st.error(f"❌ خطأ في تحميل الموديل: {e}")
        st.info(f"تأكد أن الموديل موجود في المسار: {MODEL_DIR}")
        st.stop()

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# Input
st.markdown('<p class="label">✍️ أدخل النص بالعامية الأردنية:</p>', unsafe_allow_html=True)
input_text = st.text_area(
    label="",
    placeholder="مثال: شو بدك تقلي هلق؟",
    height=150,
    label_visibility="collapsed"
)

# Beam search slider
num_beams = st.slider("جودة الترجمة (كلما زاد كلما كان أبطأ)", min_value=1, max_value=8, value=4)

# Translate button
if st.button("🔄 ترجم إلى الفصحى"):
    if input_text.strip():
        with st.spinner("جاري الترجمة..."):
            result = translate(input_text, tokenizer, model, device, num_beams)

        st.markdown('<p class="label">📖 الترجمة بالفصحى:</p>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)

        # Word count stats
        input_words  = len(input_text.split())
        output_words = len(result.split())
        st.markdown(f"""
        <div class="stats-row">
            <div class="stat-item">
                <div class="stat-value">{input_words}</div>
                كلمات المدخل
            </div>
            <div class="stat-item">
                <div class="stat-value">{output_words}</div>
                كلمات المخرج
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ الرجاء إدخال نص للترجمة")

# Examples
st.markdown("<hr class='divider'>", unsafe_allow_html=True)
st.markdown('<p class="label">💡 أمثلة جاهزة:</p>', unsafe_allow_html=True)

examples = [
    "شو هاد الحكي، ما بفهم شي",
    "وين رايح هلق يا زلمة؟",
    "هاد الموضوع كتير مهم والله",
    "بدي روح عالسوق اشتري أشياء",
]

cols = st.columns(2)
for i, ex in enumerate(examples):
    with cols[i % 2]:
        if st.button(ex, key=f"ex_{i}"):
            with st.spinner("جاري الترجمة..."):
                result = translate(ex, tokenizer, model, device)
            st.markdown('<p class="label">📖 الترجمة:</p>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-box">{result}</div>', unsafe_allow_html=True)
