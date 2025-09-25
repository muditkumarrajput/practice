# book_qa.py
import PyPDF2
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Extract text from PDF
def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
    return text

# Step 2: Preprocess text
def preprocess_text(text):
    paragraphs = text.split('\n\n')
    cleaned_paragraphs = [re.sub(r'\s+', ' ', p.strip()) for p in paragraphs if p.strip()]
    return cleaned_paragraphs

# Step 3: Convert text to embeddings
def get_embeddings(text_list):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(text_list, convert_to_tensor=True)
    return embeddings

# Step 4: Find most relevant paragraph
def find_most_relevant_paragraph(query_embedding, context_embeddings, paragraphs):
    similarities = cosine_similarity(query_embedding.reshape(1, -1), context_embeddings)
    most_similar_idx = similarities.argmax()
    return paragraphs[most_similar_idx]

# Step 5: Extract answer from paragraph
def extract_answer(paragraph, query):
    keywords = query.split()
    sentences = paragraph.split('.')
    relevant_sentences = [s for s in sentences if any(k.lower() in s.lower() for k in keywords)]
    return ' '.join(relevant_sentences)

# Step 6: QA pipeline
class BookQA:
    def __init__(self, pdf_path):
        print("Extracting book text...")
        text = extract_text_from_pdf(pdf_path)
        print("Preprocessing text...")
        self.paragraphs = preprocess_text(text)
        print("Generating embeddings...")
        self.context_embeddings = get_embeddings(self.paragraphs)
        print("Ready!")

    def answer_query(self, query):
        query_embedding = get_embeddings([query])[0]
        relevant_paragraph = find_most_relevant_paragraph(query_embedding, self.context_embeddings, self.paragraphs)
        answer = extract_answer(relevant_paragraph, query)
        return answer if answer else relevant_paragraph

# Run example
if __name__ == "__main__":
    qa_system = BookQA("hands_on_ml.pdf")
    while True:
        query = input("Ask a question (type 'exit' to quit): ")
        if query.lower() == 'exit':
            break
        answer = qa_system.answer_query(query)
        print("\nAnswer:", answer, "\n")
