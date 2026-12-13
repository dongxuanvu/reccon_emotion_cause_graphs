# Tìm nguyên nhân cảm xúc ở xa trong hội thoại RECCON

Dự án tìm những lượt thoại có thể giải thích cảm xúc của một lượt đích. Chạy các lệnh dưới đây trong PowerShell, tại thư mục chứa `requirements.txt`.

## 1. Tạo môi trường và cài thư viện

Cài Python 3.12, sau đó chạy:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Chuẩn bị dữ liệu và chạy thử

```powershell
.\.venv\Scripts\python.exe -m research.prepare --assets-only
.\.venv\Scripts\python.exe -m research.predict
```

Lệnh đầu kiểm tra dữ liệu RECCON và bộ mã hóa MiniLM, rồi tải các tệp còn thiếu nếu cần. Lệnh sau dùng mô hình đã huấn luyện để chấm [hội thoại mẫu](examples/graph_dialogue.json). Kết quả mặc định chọn lượt 5 và 6.

## 3. Chạy lại toàn bộ thí nghiệm

```powershell
.\.venv\Scripts\python.exe -m research.run
```

Lệnh này chuẩn bị dữ liệu, huấn luyện lại 12 mô hình, đánh giá, tạo bảng và hình, rồi kiểm tra kết quả. Các checkpoint và kết quả cùng tên trong `models/research/` và `results/research/` sẽ được ghi lại. Xem điểm tổng hợp trong [summary.csv](results/research/summary.csv).

## 4. Tạo PDF báo cáo

Dự án dùng Overleaf để tạo báo cáo từ tuyen_lab.tex, research_tables.tex và eda.png. PDF được lưu tại `report/tuyen_lab.pdf`.

