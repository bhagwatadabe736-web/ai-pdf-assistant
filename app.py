import streamlit as st
import pypdf
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import time

# पेज सेटिंग
st.set_page_config(page_title="Generative AI - PDF Q&A Assistant", page_icon="📄", layout="centered")

st.title("📄 Generative AI – PDF Q&A Assistant")
st.write("कोणतीही PDF अपलोड करा, प्रश्न विचारा आणि पेज नंबर संदर्भासह (Source References) अचूक उत्तर मिळवा.")

# साइडबार माहिती (कोणत्याही API Key ची गरज नाही)
with st.sidebar:
    st.header("⚙️ System Info")
    st.success("🟢 Open-Source Offline AI Active (No API Key Required)")
    if st.button("🗑️ Clear Session"):
        st.session_state.clear()
        st.rerun()
    st.markdown("---")
    st.info("ℹ️ **RAG Pipeline:** PyPDF + MiniLM Embeddings + FAISS + Google Flan-T5 Generative AI")

# दोन्ही AI मॉडेल्स लोड करणे (एकदाच लोड होतात)
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    generator = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return embedder, tokenizer, generator

with st.spinner("AI मॉडेल्स तयार होत आहेत (पहिल्यांदा फक्त ३० सेकंद लागतील)..."):
    embedder, tokenizer, generator = load_models()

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
                if not question.strip():
                    st.warning("⚠️ कृपया आधी प्रश्न टाईप करा.")
                else:
                    start_time = time.time()
                    with st.spinner("संबंधित माहिती शोधत आहे आणि उत्तर तयार करत आहे..."):
                        q_embedding = embedder.encode([question])
                        distances, indices = st.session_state.index.search(np.array(q_embedding).astype('float32'), k=2)
                        
                        retrieved_texts = []
                        source_pages = set()
                        for idx in indices[0]:
                            if idx < len(st.session_state.chunks):
                                retrieved_texts.append(st.session_state.chunks[idx])
                                source_pages.add(st.session_state.metadata[idx])
                        
                        context = " ".join(retrieved_texts)
                        
                        # Generative AI उत्तर तयार करणे
                        prompt = f"Answer the question based on the context below.\n\nContext: {context}\n\nQuestion: {question}\nAnswer:"
                        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
                        outputs = generator.generate(**inputs, max_new_tokens=150)
                        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
                        
                        elapsed_time = round(time.time() - start_time, 2)
                        
                        st.markdown("### 💡 उत्तर (Answer):")
                        st.write(answer)
                        
                        sorted_pages = sorted(list(source_pages))
                        st.info(f"📚 **Source References (Page Numbers):** Page {', '.join(map(str, sorted_pages))} | ⏱️ **Response Time:** {elapsed_time} sec")
                        
                        with st.expander("🔍 पाहिलेला संदर्भ मजकूर पहा (Retrieved Context)"):
                            st.text("\n\n".join(retrieved_texts))

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
