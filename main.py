import time
from pdf_loader import load_pdf_data
from rag_engine import FastRAG

def main():
    # Khởi tạo RAG Engine
    rag = FastRAG()
    
    # --- GIAI ĐOẠN 1: INDEXING (Chỉ cần chạy lần đầu hoặc khi đổi file PDF) ---
    print("\n--- BƯỚC 1: LOAD DỮ LIỆU ---")
    user_input = input("Bạn có muốn nạp lại dữ liệu PDF không? (y/n): ")
    if user_input.lower() == 'y':
        docs = load_pdf_data("data_source") # Đảm bảo file pdf_loader.py nằm cùng thư mục
        if docs:
            rag.index_documents(docs)
    
    # --- GIAI ĐOẠN 2: HỎI ĐÁP ---
    print("\n--- BƯỚC 2: CHAT VỚI TÀI LIỆU ---")
    while True:
        query = input("\nNhập câu hỏi (hoặc 'exit'): ")
        if query.lower() == 'exit': break
        
        start_total = time.time()
        
        # ... (đoạn code phía trên giữ nguyên) ...

        # 1. Retrieval
        context = rag.retrieve(query, top_k=5) # Tăng lên 5 để tăng cơ hội tìm thấy
        
        if not context:
            print("❌ Không tìm thấy thông tin liên quan trong tài liệu.")
            continue
        
        # --- THÊM ĐOẠN DEBUG NÀY ĐỂ KIỂM TRA ---
        print("\n🔍 AI ĐÃ ĐỌC CÁC ĐOẠN SAU:")
        for i, c in enumerate(context):
            # In ra 150 ký tự đầu tiên của mỗi đoạn để xem nó là nội dung gì
            clean_text = c.replace('\n', ' ').strip()
            print(f"   [{i+1}] {clean_text[:150]}...")
        print("-" * 30)
        # ---------------------------------------

        # 2. Generation
        answer = rag.generate_answer(query, context)
        
        # ... (đoạn code in kết quả phía dưới giữ nguyên) ...
            
        # 2. Generation
        answer = rag.generate_answer(query, context)
        
        end_total = time.time()
        
        print("\n🤖 TRẢ LỜI:")
        print(answer)
        print("-" * 30)
        print(f"⚡ Tổng thời gian: {end_total - start_total:.4f}s")
        
        # Check KPI của Mentor
        if (end_total - start_total) < 2.0:
            print("✅ ĐẠT YÊU CẦU TỐC ĐỘ (<2s)")
        else:
            print("⚠️ HƠI CHẬM (>2s)")

if __name__ == "__main__":
    main()