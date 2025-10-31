# test_rag.py
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFaceHub

class LocalTester:
    def __init__(self, index_path):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = FAISS.load_local(index_path, self.encoder.encode, allow_dangerous_deserialization=True)
        self.llm = HuggingFaceHub(repo_id='google/flan-t5-large')

    def test_query(self, question):
        # Retrieve documents
        docs = self.index.similarity_search(question, k=3)
        
        # Generate response
        context = "\n".join([d.page_content for d in docs])
        prompt = f"Answer based on context:\n{context}\n\nQuestion: {question}"
        response = self.llm(prompt)
        
        print(f"\n💬 Question: {question}")
        print(f"\n🤖 Response: {response}")
        print("\n📚 Supporting Documents:")
        for i, doc in enumerate(docs):
            print(f"{i+1}. {doc.metadata['source']} (Page {doc.metadata['page']})")
            print(f"   Excerpt: {doc.page_content[:100]}...\n")

if __name__ == "__main__":
    tester = LocalTester('D:/LLM/New_Era/demo/data/faiss_index')
    tester.test_query("What are the key points discussed about AI ethics?")