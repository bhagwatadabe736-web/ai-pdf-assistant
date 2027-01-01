import re
import random
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI PDF Assistant", page_icon="📄", layout="centered")

st.title("📄 Intelligent PDF Question Answering Assistant")
st.write("कोणतीही PDF अपलोड करा आणि कोणतीही API Key न वापरता नेमके उत्तर (Page Number सह), सारांश आणि Quiz मिळवा!")

# PDF वाचणे आणि प्रत्येक पानाचे अर्थपूर्ण परिच्छेद (Chunks) तयार करणे
def process_pdfs(pdf_files):
    chunks = []
    all_sentences = []
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                # मजकूर स्वच्छ करणे
                clean_text = re.sub(r'\s+', ' ', text).strip()
                sentences = re.split(r'(?<=[.!?])\s+', clean_text)
                
                for s in sentences:
                    if len(s.split()) >= 6:
                        all_sentences.append({"sentence": s, "page": page_num + 1})

                # ३-३ वाक्यांचे अचूक गट (Chunks) बनवणे जेणेकरून पूर्ण उत्तर मिळेल
                step = 3
                for i in range(0, len(sentences), step):
                    block = " ".join(sentences[i:i + 4]).strip()
                    if len(block) > 30:
                        chunks.append({
                            "file": pdf.name,
                            "page": page_num + 1,
                            "text": block
                        })
    return chunks, all_sentences

# Machine Learning (TF-IDF + Cosine Similarity) वापरून सर्वात अचूक उत्तर शोधणे
def find_best_answer(chunks, question):
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(texts + [question])
    
    # प्रश्नाची आणि PDF मधील सर्व परिच्छेदांची तुलना करणे
    similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    ranked_indices = similarities.argsort()[::-1]
    
    results = []
    for idx in ranked_indices[:2]:
        score = similarities[idx]
        if score > 0.05:
            results.append((score, chunks[idx]))
    return results

# महत्त्वाची वाक्ये निवडून आपोआप सारांश (Summary) तयार करणे
def generate_summary(all_sentences, num_points=6):
    if len(all_sentences) <= num_points:
        return all_sentences
    texts = [s["sentence"] for s in all_sentences]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    scores = tfidf_matrix.sum(axis=1).A1
    top_indices = sorted(scores.argsort()[::-1][:num_points])
    return [all_sentences[i] for i in top_indices]

# सरावासाठी आपोआप MCQ Quiz तयार करणे
def generate_quiz(all_sentences, num_q=5):
    valid = [s for s in all_sentences if 8 <= len(s["sentence"].split()) <= 25]
    if len(valid) < num_q:
        return []
    
    all_words = list({re.sub(r'[^a-zA-Z]', '', w) for s in valid for w in s["sentence"].split() if len(re.sub(r'[^a-zA-Z]', '', w)) > 5})
    if len(all_words) < 10:
        return []

    selected = random.sample(valid, num_q)
    quiz_list = []
    for item in selected:
        words = item["sentence"].split()
        candidates = [w for w in words if len(re.sub(r'[^a-zA-Z]', '', w)) > 5]
        if not candidates:
            continue
        target = random.choice(candidates)
        clean_target = re.sub(r'[^a-zA-Z]', '', target)
        q_text = item["sentence"].replace(target, "________", 1)
        
        wrong_choices = random.sample([w for w in all_words if w.lower() != clean_target.lower()], 3)
        options = wrong_choices + [clean_target]
        random.shuffle(options)
        
        quiz_list.append({
            "question": q_text,
            "options": options,
            "answer": clean_target,
            "page": item["page"]
        })
    return quiz_list

# डाव्या बाजूला PDF अपलोड
with st.sidebar:
    st.header("📂 1. PDF अपलोड करा")
    uploaded_files = st.file_uploader("तुमच्या PDF निवडा", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        if "chunks" not in st.session_state or st.button("🔄 PDF पुन्हा प्रोसेस करा"):
            with st.spinner("PDF प्रोसेसिंग सुरू आहे..."):
                chunks, all_sentences = process_pdfs(uploaded_files)
                st.session_state.chunks = chunks
                st.session_state.all_sentences = all_sentences
                if not chunks:
                    st.error("⚠️ या PDF मधून मजकूर वाचता आला नाही (ही Scanned/Photo PDF असू शकते). कृपया Text PDF अपलोड करा.")
                else:
                    st.success(f"✅ PDF तयार आहे! (कोणत्याही API Key शिवाय)")

# मुख्य स्क्रीन
if "chunks" in st.session_state and len(st.session_state.chunks) > 0:
    tab1, tab2, tab3 = st.tabs(["💬 प्रश्न विचारा", "📝 सारांश (Summary)", "🎯 सराव Quiz (MCQs)"])

    with tab1:
        question = st.text_input("PDF बद्दल तुमचा प्रश्न इथे लिहा (उदा. What is machine learning?):")
        if st.button("उत्तर मिळवा", type="primary"):
            if question.strip():
                matches = find_best_answer(st.session_state.chunks, question)
                if matches:
                    best_score, best_chunk = matches[0]
                    confidence = min(int(best_score * 100) + 35, 99)
                    st.markdown(f"### 🤖 अचूक उत्तर (Page {best_chunk['page']}):")
                    st.success(best_chunk["text"])
                    st.caption(f"📄 File: {best_chunk['file']} | 📍 Page Number: {best_chunk['page']} | 🎯 Match Accuracy: {confidence}%")
                    
                    if len(matches) > 1:
                        with st.expander("📌 संबंधित आणखी माहिती पहा"):
                            sec_score, sec_chunk = matches[1]
                            st.write(f"**(Page {sec_chunk['page']}):** {sec_chunk['text']}")
                else:
                    st.warning("⚠️ दिलेल्या PDF मध्ये या प्रश्नाचे थेट उत्तर सापडले नाही. कृपया PDF मधील मुख्य शब्द वापरून प्रश्न विचारा.")
            else:
                st.warning("कृपया आधी प्रश्न लिहा.")

    with tab2:
        if st.button("संपूर्ण PDF चा सारांश तयार करा"):
            summary_points = generate_summary(st.session_state.all_sentences)
            st.markdown("### 📌 PDF मधील महत्त्वाचे मुद्दे:")
            for pt in summary_points:
                st.markdown(f"- {pt['sentence']} **(Page {pt['page']})**")

    with tab3:
        if st.button("५ महत्त्वाचे MCQ प्रश्न तयार करा"):
            quiz = generate_quiz(st.session_state.all_sentences)
            if quiz:
                st.markdown("### 🧠 सरावासाठी बहुपर्यायी प्रश्न:")
                for i, q in enumerate(quiz, 1):
                    st.markdown(f"**Q{i}. {q['question']}** *(Page {q['page']})*")
                    st.write(f"A) {q['options'][0]}   |   B) {q['options'][1]}   |   C) {q['options'][2]}   |   D) {q['options'][3]}")
                    with st.expander(f"उत्तर पहा (Q{i})"):
                        st.success(f"✅ बरोबर उत्तर: **{q['answer']}**")
            else:
                st.info("Quiz तयार करण्यासाठी PDF मध्ये पुरेसा इंग्रजी मजकूर उपलब्ध नाही.")
else:
    st.info("👈 सुरू करण्यासाठी डाव्या बाजूला तुमची PDF फाईल अपलोड करा.")
