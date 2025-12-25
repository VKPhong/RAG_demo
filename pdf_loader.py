import os
from pypdf import PdfReader

def load_pdf_data(folder_path="data_source"):
    documents = []
    print(f"--- ĐANG ĐỌC FILE TỪ: {folder_path} ---")

    # Lấy danh sách file PDF
    if not os.path.exists(folder_path):
        os.makedirs(folder_path) # Tạo folder nếu chưa có
        print(f"Đã tạo thư mục '{folder_path}'. Hãy bỏ file PDF vào đó!")
        return []

    files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
    
    if not files:
        print("Chưa thấy file PDF nào cả!")
        return []

    # Đọc từng file
    doc_id = 0
    for file_name in files:
        path = os.path.join(folder_path, file_name)
        print(f"-> Đang đọc: {file_name}")
        
        try:
            reader = PdfReader(path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            
            # Cắt nhỏ văn bản (Chunking) - Mỗi đoạn 500 ký tự
            chunk_size = 500
            chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
            
            for chunk in chunks:
                if len(chunk) > 50: # Chỉ lấy đoạn dài > 50 ký tự
                    documents.append({
                        "id": doc_id,
                        "content": chunk,
                        "source": file_name
                    })
                    doc_id += 1
        except Exception as e:
            print(f"Lỗi file {file_name}: {e}")

    print(f"--- XONG! Đã tách được {len(documents)} đoạn dữ liệu ---")
    return documents

# Test chạy thử
if __name__ == "__main__":
    data = load_pdf_data()
    if data:
        print("\nVí dụ nội dung đoạn đầu tiên:")
        print(data[0]['content'])