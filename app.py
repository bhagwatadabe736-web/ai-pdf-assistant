import streamlit as st
from pypdf import PdfReader
from groq import Groq

# 👇 इथे डबल कोट्सच्या आत तुझी 'gsk_...' ने सुरू होणारी Groq API Key पेस्ट कर
api_key = st.secrets["GROQ_API_KEY"]

st.set_page_config(page_title="AI PDF Assistant", page_icon="📄", layout="centered")

st.title("📄 Intelligent PDF Assistant")
st.write("कोणतीही PDF अपलोड करा आणि त्यातून प्रश्न विचारा, सारांश (Summary) काढा किंवा Quiz तयार करा!")

def extract_text_from_pdfs(pdf_files):
    full_text = ""
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                full_text += f"\n--- Page {page_num + 1} ---\n{text}"
    return full_text

def ask_groq(prompt_text):
    client = Groq(api_key=api_key.strip())
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt_text}],
        model="openai/gpt-oss-20b",
    )
    return chat_completion.choices[0].message.content

with st.sidebar:
    st.header("📂 1. PDF अपलोड करा")
    uploaded_files = st.file_uploader("तुमच्या PDF निवडा", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        if "pdf_text" not in st.session_state or st.button("🔄 PDF पुन्हा प्रोसेस करा"):
            with st.spinner("PDF वाचणे सुरू आहे..."):
                st.session_state.pdf_text = extract_text_from_pdfs(uploaded_files)
                st.success("✅ PDF तयार आहे! आता तुम्ही प्रश्न विचारू शकता.")

if "pdf_text" in st.session_state and st.session_state.pdf_text:
    tab1, tab2, tab3 = st.tabs(["💬 प्रश्न विचारा", "📝 सारांश (Summary)", "🎯 सराव Quiz (MCQs)"])

    with tab1:
        question = st.text_input("PDF बद्दल तुमचा प्रश्न इथे लिहा:")
        if st.button("उत्तर मिळवा", type="primary"):
            if question:
                with st.spinner("AI उत्तर शोधत आहे..."):
                    prompt = f"""
                    खालील PDF मजकुराच्या आधारे युजरच्या प्रश्नाचे अचूक उत्तर द्या.
                    उत्तर देताना ते कोणत्या Page नंबरवर आहे तेही नमूद करा.
                    जर उत्तर PDF मध्ये नसेल तर 'दिलेल्या PDF मध्ये ही माहिती उपलब्ध नाही' असे सांगा.

                    PDF मजकूर:
                    {st.session_state.pdf_text[:25000]}

                    प्रश्न: {question}
                    """
                    answer = ask_groq(prompt)
                    st.markdown("### 🤖 AI चे उत्तर:")
                    st.write(answer)
            else:
                st.warning("कृपया आधी प्रश्न लिहा.")

    with tab2:
        if st.button("संपूर्ण PDF चा सारांश तयार करा"):
            with st.spinner("सारांश तयार होत आहे..."):
                prompt = f"खालील PDF मजकुराचा सोप्या भाषेत आणि महत्त्वाच्या मुद्द्यांसह (Bullet points) सारांश तयार करा:\n\n{st.session_state.pdf_text[:25000]}"
                summary = ask_groq(prompt)
                st.markdown("### 📌 महत्त्वाचा सारांश:")
                st.write(summary)

    with tab3:
        if st.button("५ महत्त्वाचे MCQ प्रश्न तयार करा"):
            with st.spinner("प्रश्नावली तयार होत आहे..."):
                prompt = f"खालील PDF मजकुरावर आधारित ५ महत्त्वाचे बहुपर्यायी प्रश्न (MCQs) तयार करा आणि शेवटी त्यांची बरोबर उत्तरे द्या:\n\n{st.session_state.pdf_text[:25000]}"
                quiz = ask_groq(prompt)
                st.markdown("### 🧠 सरावासाठी प्रश्न:")
                st.write(quiz)
else:
    st.info("👈 सुरू करण्यासाठी डाव्या बाजूला (किंवा वरच्या बाणावर क्लिक करून) तुमची PDF फाईल अपलोड करा.")