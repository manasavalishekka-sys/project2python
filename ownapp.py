import re
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pypdf import PdfReader
import docx
from bs4 import BeautifulSoup

# 1. Extract text from TXT, PDF, Word (.docx), and HTML files
def extract_text(uploaded_file):
    if uploaded_file is None:
        return ""
    
    file_name = uploaded_file.name.lower()
    
    if file_name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    
    elif file_name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    
    elif file_name.endswith(".docx"):
        doc = docx.Document(uploaded_file)
        return "\n".join(para.text for para in doc.paragraphs)
    
    elif file_name.endswith((".html", ".htm")):
        soup = BeautifulSoup(uploaded_file.read(), "html.parser")
        return soup.get_text(separator="\n", strip=True)
    
    return ""

# 2. Clean Regex Function to Capture Only Real Abbreviations
def extract_abbreviations_regex(text):
    # Remove References section at the end so citations aren't scanned
    text = re.split(r'\n\s*(?:References|REFERENCES|Bibliography)\s*\n', text)[0]
    
    # Fix hyphenated line-breaks from PDFs (e.g., "Founda-\ntion" -> "Foundation")
    text = re.sub(r'([a-z])-\s+([a-z])', r'\1\2', text)
    clean_text = re.sub(r'\s+', ' ', text)
    
    results = []
    seen_roots = set()
    
    def add_entry(abbr, full_term):
        abbr = re.sub(r"[’']s$", "", abbr.strip())
        full_term = re.sub(r"[’']s$", "", full_term.strip(" ,.;:-"))
        abbr = re.sub(r'\s+[a-z]+$', '', abbr)
        full_term = re.sub(r'\s+codes$', '', full_term, flags=re.IGNORECASE)
        
        # Exclude math/equation variables ending in lowercase subscripts other than plural 's'
        if re.search(r'[a-rt-z]$', abbr):
            return
            
        full_term = re.sub(r"^(?:s|the|a|an|in|on|by|with|for|of|and|using|used|called|as|to|from)\s+", "", full_term, flags=re.IGNORECASE)
        root_key = re.sub(r's$', '', abbr).upper()
        
        if abbr and full_term and root_key not in seen_roots and len(full_term.split()) >= 2:
            seen_roots.add(root_key)
            results.append(f"* {abbr}: {full_term}")

    # Pattern A: Standard "full term (ABBR)"
    pattern_std = re.compile(r'([A-Za-z][A-Za-z\s\-\–\—’\']{3,85}?)\s*\(([A-Z][A-Za-z0-9&\s\-’\']{1,12})\)')
    for phrase, abbr in pattern_std.findall(clean_text):
        if sum(1 for c in abbr if c.isupper()) < 2:
            continue
        words = phrase.strip().split()
        core_len = sum(1 for c in abbr if c.isupper() or c == '&')
        candidate_words = words[-min(len(words), core_len + 2):]
        first_char = abbr[0].lower()
        for i, w in enumerate(candidate_words):
            if w.lower().startswith(first_char):
                candidate_words = candidate_words[i:]
                break
        add_entry(abbr, " ".join(candidate_words))

    # Pattern B: ", i.e., ABBR"
    pattern_ie = re.compile(r'([A-Za-z][A-Za-z\s\-]{3,60}?),\s*i\.e\.,\s*([A-Z]{2,8}s?)\b')
    for phrase, abbr in pattern_ie.findall(clean_text):
        words = phrase.strip().split()
        add_entry(abbr, " ".join(words[-sum(1 for c in abbr if c.isupper()):]))

    # Pattern C: Reversed "ABBR (full term)"
    pattern_rev = re.compile(r'\b([A-Z]{2,8}s?)\s*\(([A-Za-z][A-Za-z\s\-]{5,70})\)')
    for abbr, full_term in pattern_rev.findall(clean_text):
        if not full_term.isupper():
            add_entry(abbr, full_term)

    return results

# 3. App User Interface
st.header("Input to AI")

question = st.text_input("Enter your question:")
uploaded_files = st.file_uploader(
    "Upload attachment:",
    type=["txt", "pdf", "docx", "html", "htm"],
    accept_multiple_files=True
)

# 4. Initialize Cloud LLM (Groq)
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=st.secrets["GROQ_API_KEY"],
    temperature=0.3
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a helpful AI assistant. Use the provided document context to answer "
        "the user's question accurately. If the context is empty, answer directly without "
        "adding introductory filler lines."
    )),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}")
])

# 5. Process Input and Display Response
if question:
    st.header("AI Response:")
    
    # Case A: Empty context (Question 1 fixed lines)
    if not uploaded_files:
        st.write("I'm happy to play along.")
        st.write("Since the context is empty, I'll answer the question directly:")
        with st.spinner("Generating response..."):
            response = (qa_prompt | llm).invoke({"context": "", "question": question})
            st.write(response.content)
            
    # Case B: Abbreviation Index for 1 or multiple files (Question 2)
    elif "abbreviation" in question.lower():
        for file in uploaded_files:
            st.subheader(f"Index for all the abbreviations in {file.name}")
            abbr_list = extract_abbreviations_regex(extract_text(file))
            if abbr_list:
                st.markdown("\n".join(abbr_list))
            else:
                st.warning(f"No abbreviations found in {file.name}.")
                
    # Case C: Standard Document Q&A (Question 1 with attachment)
    else:
        combined_text = "\n\n".join(
            f"--- {f.name} ---\n{extract_text(f)}" for f in uploaded_files
        )
        with st.spinner("Generating response..."):
            response = (qa_prompt | llm).invoke({"context": combined_text[:8000], "question": question})
            st.write(response.content)
