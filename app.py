import streamlit as st
from pypdf import PdfReader
from groq import Groq

st.set_page_config(page_title="AI PDF Assistant", page_icon="📄", layout="centered")

st.title("📄 Intelligent PDF Question Answering Assistant")
st.write("कोणतीही PDF अपलोड करा आणि त्यातून नेमके व अचूक उत्तर (Page Number सह), सारांश किंवा Quiz मिळवा!")

# Secrets मधून API Key घेणे
try:
    api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    api_key = ""

# PDF मधील सर्व पाने वाचणे
def extract_pages_from_pdfs(pdf_files):
    pages_data = []
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages_data.append({
                    "file": pdf.name,
                    "page": page_num + 1,
                    "text": text.strip()
                })
    return pages_data

# प्रश्नाशी संबंधित नेमकी पाने शोधणे (अचूक उत्तरासाठी)
def find_relevant_pages(pages_data, question, top_k=6):
    clean_q = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in question)
    q_words = set(clean_q.split())
    stop_words = {"what", "is", "the", "a", "an", "in", "on", "of", "for", "to", "and", "how", "why", "explain", "tell", "me", "about", "define", "write"}
    keywords = q_words - stop_words

    scored_pages = []
    for item in pages_data:
        page_lower = item["text"].lower()
        score = sum(page_lower.count(word) for word in keywords)
        scored_pages.append((score, item))

    scored_pages.sort(key=lambda x: x[0], reverse=True)
    selected = [item for score, item in scored_pages[:top_k]]

    if not selected:
        selected = pages_data[:top_k]

    context = ""
    for item in selected:
        context += f"\n--- [File: {item['file']} | Page {item['page']}] ---\n{item['text']}\n"
    return context[:24000]

# भविष्यात मॉडेल बंद झाले तरी वेबसाइट न थांबण्यासाठी Auto-Fallback सिस्टीम
def ask_groq(prompt_text):
    client = Groq(api_key=api_key.strip())
    models_to_try = [
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "gemma2-9b-it"
    ]
    last_error = None
    for model_name in models_to_try:
        try:
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict, factual PDF Question Answering Assistant. "
                            "Answer the user's question ONLY using the provided PDF text. "
                            "Read the exact question carefully and answer specifically what is asked. "
                            "Do NOT give unrelated information. Do NOT guess or make up facts. "
                            "Always mention the exact Page Number in brackets like (Page 3). "
                            "If the answer is not in the provided text, say: 'दिलेल्या PDF मध्ये या प्रश्नाचे उत्तर उपलब्ध नाही.'"
                        )
                    },
                    {"role": "user", "content": prompt_text}
                ],
                model=model_name,
                temperature=0.0,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            last_error = e
            continue
    return f"⚠️ तांत्रिक त्रुटी आली आहे: {last_error}"

# डाव्या बाजूला PDF अपलोड
with st.sidebar:
    st.header("📂 1. PDF अपलोड करा")
    uploaded_files = st.file_uploader("तुमच्या PDF निवडा", type=["pdf"], accept_multiple_files=True)

    if uploaded_files:
        if "pages_data" not in st.session_state or st.button("🔄 PDF पुन्हा प्रोसेस करा"):
            with st.spinner("PDF वाचणे सुरू आहे..."):
                pages = extract_pages_from_pdfs(uploaded_files)
                st.session_state.pages_data = pages
                if len(pages) == 0:
                    st.error("⚠️ या PDF मध्ये वाचता येण्यासारखा मजकूर नाही (ही Scanned/Photo PDF असू शकते). कृपया Text PDF अपलोड करा.")
                else:
                    st.success(f"✅ एकूण {len(pages)} पाने यशस्वीरित्या वाचली गेली आहेत!")

# मुख्य स्क्रीन
if "pages_data" in st.session_state and len(st.session_state.pages_data) > 0:
    if not api_key:
        st.error("⚠️ कृपया Streamlit Cloud च्या Secrets मध्ये 'GROQ_API_KEY' सेव्ह करा.")
    else:
        tab1, tab2, tab3 = st.tabs(["💬 प्रश्न विचारा", "📝 सारांश (Summary)", "🎯 सराव Quiz (MCQs)"])

        with tab1:
            question = st.text_input("PDF बद्दल तुमचा नेमका प्रश्न इथे लिहा:")
            if st.button("उत्तर मिळवा", type="primary"):
                if question.strip():
                    with st.spinner("नेमके उत्तर शोधत आहे..."):
                        relevant_context = find_relevant_pages(st.session_state.pages_data, question)
                        prompt = f"""
                        PDF मधील संदर्भ (Context):
                        {relevant_context}

                        युजरचा प्रश्न: {question}

                        सूचना: फक्त वरील संदर्भातून युजरच्या प्रश्नाचे नेमके, मुद्देसूद उत्तर द्या आणि Page Number लिहा.
                        """
                        answer = ask_groq(prompt)
                        st.markdown("### 🤖 अचूक उत्तर:")
                        st.write(answer)
                else:
                    st.warning("कृपया आधी प्रश्न लिहा.")

        with tab2:
            if st.button("संपूर्ण PDF चा सारांश तयार करा"):
                with st.spinner("सारांश तयार होत आहे..."):
                    full_sample = "\n".join([f"[Page {p['page']}] {p['text']}" for p in st.session_state.pages_data])[:24000]
                    prompt = f"खालील PDF मजकुराचा मुद्देसूद (Bullet points) सारांश तयार करा:\n\n{full_sample}"
                    summary = ask_groq(prompt)
                    st.markdown("### 📌 महत्त्वाचा सारांश:")
                    st.write(summary)

        with tab3:
            if st.button("५ महत्त्वाचे MCQ प्रश्न तयार करा"):
                with st.spinner("प्रश्नावली तयार होत आहे..."):
                    full_sample = "\n".join([f"[Page {p['page']}] {p['text']}" for p in st.session_state.pages_data])[:24000]
                    prompt = f"खालील PDF मजकुरावर आधारित ५ महत्त्वाचे बहुपर्यायी प्रश्न (MCQs) तयार करा आणि शेवटी त्यांची बरोबर उत्तरे द्या:\n\n{full_sample}"
                    quiz = ask_groq(prompt)
                    st.markdown("### 🧠 सरावासाठी प्रश्न:")
                    st.write(quiz)
else:
    st.info("👈 सुरू करण्यासाठी डाव्या बाजूला तुमची PDF फाईल अपलोड करा.")
