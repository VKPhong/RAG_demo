import os
import time
import google.generativeai as genai
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google.api_core import retry # Import thư viện retry chuẩn của Google

load_dotenv()

# Cấu hình Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class FastRAG:
    def __init__(self):
        # 1. Kết nối Qdrant
        self.q_client = QdrantClient(url="http://localhost:6333")
        self.collection = "mentor_challenge"
        
        # 2. Embedding Model
        print("⏳ Đang load model Embedding (Local)...")
        # Model này hỗ trợ tốt cả Tiếng Việt và Tiếng Anh
        # Vẫn chạy local và nhanh
        print("⏳ Đang load model Multilingual (Hỗ trợ Tiếng Việt)...")
        self.embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        # 3. LLM - DÙNG ALIAS CHUNG (Để tránh lỗi 404)
        self.model_name = 'gemini-flash-latest'
        self.model = genai.GenerativeModel(self.model_name)
        print(f"✅ Đã kết nối Gemini: {self.model_name}")
        
        if not self.q_client.collection_exists(self.collection):
            self.q_client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )

    def index_documents(self, documents):
        print(f"🚀 Bắt đầu index {len(documents)} chunks...")
        points = []
        for doc in documents:
            vector = self.embedder.encode(doc['content']).tolist()
            payload = {
                "content": doc['content'],
                "source": doc['source']
            }
            points.append(PointStruct(id=doc['id'], vector=vector, payload=payload))
            
            if len(points) >= 100:
                self.q_client.upsert(collection_name=self.collection, points=points)
                points = []
        
        if points: 
            self.q_client.upsert(collection_name=self.collection, points=points)
        print("✅ Index hoàn tất!")

    def retrieve(self, query, top_k=3):
        t1 = time.time()
        query_vector = self.embedder.encode(query).tolist()
        
        try:
            search_result = self.q_client.query_points(
                collection_name=self.collection,
                query=query_vector,
                limit=top_k
            )
            hits = search_result.points
        except AttributeError:
            hits = self.q_client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=top_k
            )
        
        results = [hit.payload['content'] for hit in hits]
        t2 = time.time()
        print(f"⏱️ Thời gian Retrieval: {t2-t1:.4f}s") 
        return results

    def generate_answer(self, query, context_chunks):
        t1 = time.time()
        
        context_text = "\n---\n".join(context_chunks)
        
        prompt = f"""
        Bạn là trợ lý AI thông minh. 
        Dựa vào các đoạn văn bản sau, hãy trả lời câu hỏi một cách ngắn gọn, súc tích.
        
        THÔNG TIN:
        {context_text}
        
        CÂU HỎI: {query}
        """
        
        # THÊM CƠ CHẾ TỰ ĐỘNG THỬ LẠI KHI GẶP LỖI 429
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.model.generate_content(prompt)
                t2 = time.time()
                print(f"⏱️ Thời gian Gemini suy nghĩ: {t2-t1:.4f}s")
                return response.text
            except Exception as e:
                if "429" in str(e):
                    wait_time = (attempt + 1) * 5
                    print(f"⚠️ Google đang bận (Lỗi 429). Đợi {wait_time}s rồi thử lại...")
                    time.sleep(wait_time)
                else:
                    return f"Lỗi AI: {str(e)}"
        
        return "❌ Hệ thống đang quá tải, vui lòng thử lại sau."