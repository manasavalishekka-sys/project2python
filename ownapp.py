import re
import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pypdf import PdfReader
import docx
from bs4 import BeautifulSoup

# 1. Extract text from a single uploaded file (TXT, PDF, Word, HTML)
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
        abbr = abbr.strip()
        full_term = full_term.strip(" ,.;:-")
        
        # Strip possessive "'s" or "’s" from both abbreviation and full term (e.g., SEC’s -> SEC)
        abbr = re.sub(r"[’']s$", "", abbr)
        full_term = re.sub(r"[’']s$", "", full_term)
        
        # Strip trailing lowercase words like "codes" (e.g., "IPC codes" -> "IPC")
        abbr = re.sub(r'\s+[a-z]+$', '', abbr)
        full_term = re.sub(r'\s+codes$', '', full_term, flags=re.IGNORECASE)
        
        # Exclude math/equation variables ending in lowercase subscripts other than plural 's' (e.g., TDi, UTEj, TUi)
        if re.search(r'[a-rt-z]$', abbr):
            return
            
        # Remove leading filler words
        full_term = re.sub(r"^(?:s|the|a|an|in|on|by|with|for|of|and|using|used|called|as|to|from)\s+", "", full_term, flags=re.IGNORECASE)
        
        # Deduplicate using singular uppercase root (so "IPC" and "IPCs" don't repeat)
        root_key = re.sub(r's$', '', abbr).upper()
        
        if abbr and full_term and root_key not in seen_roots and len(full_term.split()) >= 2:
            seen_roots.add(root_key)
            results.append(f"* {abbr}: {full_term}")

    # Pattern A: Standard "full term (ABBR)" — supports possessive (SEC’s)
    pattern_std = re.compile(r'([A-Za-z][A-Za-z\s\-\–\—’\']{3,85}?)\s*\(([A-Z][A-Za-z0-9&\s\-’\']{1,12})\)')
    for phrase, abbr in pattern_std.findall(clean_text):
        if sum(1 for c in abbr if c.isupper()) < 2:
            continue
        words = phrase.strip().split()
        core_len = sum(1 for c in abbr if c.isupper() or c == '&')
        take_words = min(len(words), core_len + 2)
        candidate_words = words[-take_words:]
        
        first_char = abbr[0].lower()
        for i, w in enumerate(candidate_words):
            if w.lower().startswith(first_char):
                candidate_words = candidate_words[i:]
                break
        add_entry(abbr, " ".join(candidate_words))

    # Pattern B: ", i.e., ABBR" (e.g., "public research institutions, i.e., PRIs")
    pattern_ie = re.compile(r'([A-Za-z][A-Za-z\s\-]{3,60}?),\s*i\.e\.,\s*([A-Z]{2,8}s?)\b')
    for phrase, abbr in pattern_ie.findall(clean_text):
        words = phrase.strip().split()
        core_len = sum(1 for c in abbr if c.isupper())
        candidate_words = words[-core_len:]
        add_entry(abbr, " ".join(candidate_words))

    # Pattern C: Reversed "ABBR (full term)" (e.g., "IPCs (International Patent Classifications)")
    pattern_rev = re.compile(r'\b([A-Z]{2,8}s?)\s*\(([A-Za-z][A-Za-z\s\-]{5,70})\)')
    for abbr, full_term in pattern_rev.findall(clean_text):
        if not full_term.isupper():
            add_entry(abbr, full_term)

    return results

# 3. App User Interface (Now accepts multiple files!)
st.header("Input to AI")

question = st.text_input("Enter your question:")
uploaded_files = st.file_uploader(
    "Upload attachment:", 
    type=["txt", "pdf", "docx", "html", "htm"],
    accept_multiple_files=True
)

# 4. Initialize Ollama Model for General Q&A (Question 1)
llm = ChatOllama(model="llama3.2:latest", temperature=0.3)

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
    
    # Question 1: Empty context fixed lines (when no files are uploaded)
    if not uploaded_files:
        st.write("I'm happy to play along.")
        st.write("Since the context is empty, I'll answer the question directly:")
        with st.spinner("Generating response..."):
            chain = qa_prompt | llm
            response = chain.invoke({"context": "", "question": question})
            st.write(response.content)
            
    # Question 2: Abbreviation Index for 1 or multiple files
    elif "abbreviation" in question.lower():
        for file in uploaded_files:
            st.subheader(f"Index for all the abbreviations in {file.name}")
            file_text = extract_text(file)
            abbr_list = extract_abbreviations_regex(file_text)
            if abbr_list:
                st.markdown("\n".join(abbr_list))
            else:
                st.warning(f"No abbreviations found in {file.name}.")
                
    # Question 1: Standard Document Q&A (combines text if multiple files are uploaded)
    else:
        combined_text = "\n\n".join(
            f"--- {f.name} ---\n{extract_text(f)}" for f in uploaded_files
        )
        with st.spinner("Generating response..."):
            chain = qa_prompt | llm
            response = chain.invoke({"context": combined_text[:8000], "question": question})
            st.write(response.content)