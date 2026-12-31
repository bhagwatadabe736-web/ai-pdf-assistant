import streamlit as st
import pypdf
from google import genai
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import time

# पेज सेटिंग
st.set_page_config(page_title="Generative AI - PDF Q&A Assistant", page_icon="📄", layout="centered")

st.title("📄 Generative AI – PDF Q&A Assistant")
st.write("कोणतीही PDF अपलोड करा, प्रश्न विचारा आणि पेज नंबर संदर्भासह (Source References) अचूक उत्तर मिळवा.")

# साइडबार सेटिंग
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key:", type="password")
    if st.button("🗑️ Clear Session"):
        st.session_state.clear()
        st.rerun()
    st.markdown("---")
    st.info("ℹ️ **RAG Pipeline:** PyPDF + SentenceTransformers + FAISS + Gemini AI")

# Embedding मॉडेल लोड करणे
@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedder = load_embedder()

# PDF अपलोड बॉक्स
uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file is not None:
    try:
        if "processed_file" not in st.session_state or st.session_state.processed_file != uploaded_file.name:
            with st.spinner("PDF वाचत आहे आणि Vector Index तयार करत आहे..."):
                reader = pypdf.PdfReader(uploaded_file)
                chunks = []
                metadata = []
                
                for page_num, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text and text.strip():
                        step = 400
                        for i in range(0, len(text), step):
                            chunk = text[i:i+500].strip()
                            if len(chunk) > 30:
                                chunks.append(chunk)
                                metadata.append(page_num + 1)
                
                if not chunks:
                    st.error("❌ Error: या PDF मध्ये वाचण्यायोग्य मजकूर आढळला नाही.")
                else:
                    embeddings = embedder.encode(chunks)
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatL2(dimension)
                    index.add(np.array(embeddings).astype('float32'))
                    
                    st.session_state.chunks = chunks
                    st.session_state.metadata = metadata
                    st.session_state.index = index
                    st.session_state.processed_file = uploaded_file.name
                    st.session_state.total_pages = len(reader.pages)
                    st.success(f"✅ Document Ready! एकूण {len(reader.pages)} पाने आणि {len(chunks)} चंक्स प्रोसेस झाले आहेत.")
        else:
            st.success(f"✅ Document Ready! ({st.session_state.processed_file} - {st.session_state.total_pages} पाने)")

        if "index" in st.session_state:
            st.markdown("---")
            question = st.text_input("❓ तुमचा प्रश्न विचारा (Ask a question from the PDF):")
            
            if st.button("🔍 Ask Assistant"):
                if not api_key:
                    st.error("⚠️ कृपया डाव्या बाजूच्या Sidebar मध्ये तुमची Gemini API Key टाका!")
                elif not question.strip():
                    st.warning("⚠️ कृपया आधी प्रश्न टाईप करा.")
                else:
                    start_time = time.time()
                    with st.spinner("संबंधित माहिती शोधत आहे आणि उत्तर तयार करत आहे..."):
                        q_embedding = embedder.encode([question])
                        distances, indices = st.session_state.index.search(np.array(q_embedding).astype('float32'), k=3)
                        
                        retrieved_texts = []
                        source_pages = set()
                        for idx in indices[0]:
                            if idx < len(st.session_state.chunks):
                                retrieved_texts.append(f"[Page {st.session_state.metadata[idx]}]: {st.session_state.chunks[idx]}")
                                source_pages.add(st.session_state.metadata[idx])
                        
                        context = "\n\n".join(retrieved_texts)
                        
                        prompt = f"""You are a helpful PDF Q&A Assistant. Answer the user's question strictly based ONLY on the provided context below. 
If the answer is not present in the context, clearly say: "The uploaded PDF does not contain sufficient information to answer this question."

Context:
{context}

Question: {question}
Answer:"""
                        
                        client = genai.Client(api_key=api_key.strip())
                        
                        # उपलब्ध असलेले फ्री मॉडेल आपोआप तपासणे
                        models_to_try = [
                            'gemini-2.5-flash-lite',
                            'gemini-2.0-flash',
                            'gemini-2.0-flash-lite',
                            'gemini-1.5-flash',
                            'gemini-2.5-flash'
                        ]
                        
                        response = None
                        last_error = ""
                        for model_name in models_to_try:
                            try:
                                response = client.models.generate_content(
                                    model=model_name,
                                    contents=prompt,
                                )
                                if response and response.text:
                                    break
                            except Exception as model_err:
                                last_error = str(model_err)
                                continue
                        
                        if response and response.text:
                            elapsed_time = round(time.time() - start_time, 2)
                            st.markdown("### 💡 उत्तर (Answer):")
                            st.write(response.text)
                            
                            sorted_pages = sorted(list(source_pages))
                            st.info(f"📚 **Source References (Page Numbers):** Page {', '.join(map(str, sorted_pages))} | ⏱️ **Response Time:** {elapsed_time} sec")
                            
                            with st.expander("🔍 पाहिलेला संदर्भ मजकूर पहा (Retrieved Context)"):
                                st.text(context)
                        else:
                            st.error(f"❌ सर्व मॉडेल्सचा कोटा संपला आहे. कृपया नवीन Gmail ने API Key बनवा. तपशील: {last_error}")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
