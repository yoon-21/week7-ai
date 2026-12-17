# BÁO CÁO KẾT QUẢ THỰC HÀNH TUẦN 7

- **Ngày hoàn thành:** 17/12/2026
- **Nội dung:** Cài đặt môi trường, chạy lại toàn bộ 14 tệp mã nguồn trong thư mục `code/` cùng dữ liệu trong `data/`, lưu kết quả vào `ket_qua.txt` và đẩy lên GitHub.

---

## 1. Hồi quy & Phân loại cơ bản (Bài 01 – 05)

| Bài | Tệp mã nguồn | Kết quả chính | Nhận xét ngắn |
| :--- | :--- | :--- | :--- |
| 01 | `01_linreg.py` | Hệ số: `[0.88, -0.27]`, Hệ số chặn: `1.6`<br>RMSE: `0.71` \| $R^2$: `0.897`<br>Dự đoán điểm (6h học, vắng 1 buổi): `6.6` | Mô hình giải thích tốt dữ liệu ($R^2 \approx 0.90$); giờ học tác động dương, số buổi vắng tác động âm. |
| 02 | `02_gradient_descent.py` | `epoch 0`: MSE = `30.053` → `epoch 500`: `0.654` → `epoch 1000–1500`: `0.652`<br>Tham số: `w = 0.873`, `b = 0.915` | Hàm mất mát hội tụ nhanh và ổn định từ khoảng epoch 1000. |
| 03 | `03_logistic.py` | Accuracy: `0.867`<br>Xác suất đỗ theo giờ học: 1h (`0.004`), 2h (`0.023`), 3h (`0.131`), 4h (`0.492`), 6h (`0.976`) | Ngưỡng xác suất đỗ ~50% nằm quanh mức 4 giờ học. |
| 04 | `04_knn_scratch.py` | Accuracy (`k=5`): `0.978` | Hiệu năng rất cao trên bộ dữ liệu phân loại Iris. |
| 05 | `05_tree.py` | Accuracy: `0.933`<br>Các ngưỡng tách chính dựa trên `rong_canh` (`0.70`, `1.55`) và `dai_canh` (`4.85`, `4.95`) | Cây quyết định dễ diễn giải, đạt độ chính xác cao dù hơi thấp hơn k-NN trên tập kiểm thử. |

---

## 2. Học không giám sát & Học tăng cường (Bài 06 – 07)

- **06 (`06_kmeans_scratch.py`):**
  - Hội tụ sau **8 vòng lặp**.
  - Tâm cụm (thu nhập, điểm chi tiêu): `[29.0, 73.5]`, `[60.3, 49.0]`, `[88.3, 24.9]`.
  - Kích thước 3 cụm: `[50, 60, 40]`.

- **07 (`07_qlearning.py`):**
  - Ma trận chính sách (policy) tối ưu tìm được hướng đi từ mọi ô về đích `G` (tránh chướng ngại vật `X`):
    ```text
    v v > v
    v v X v
    v v v v
    > > > G
    ```

---

## 3. Mạng Nơ-ron & Học sâu (Bài 08 – 14)

| Bài | Tệp mã nguồn | Kết quả chính | Nhận xét ngắn |
| :--- | :--- | :--- | :--- |
| 08 | `08_perceptron.py` | AND: `w=[0.2, 0.1], b=-0.2`, acc = `1.00`<br>OR: `w=[0.1, 0.1], b=0.0`, acc = `1.00`<br>XOR: `w=[-0.1, 0.0], b=0.1`, acc = `0.50` | Perceptron đơn lớp học được hàm tuyến tính (AND, OR) nhưng không tách được bài toán phi tuyến (XOR). |
| 09 | `09_forward_backward.py` | Forward: `h=[0.646, 0.668]`, `p=0.542`, `L=0.21`<br>Backward: `dL/dW2=[-0.147, -0.152]`, `dL/dW1=[[-0.036, 0.025], [-0.0, 0.0]]` | Minh họa tính toán lan truyền tiến và ngược qua gradient. |
| 10 | `10_mlp_scratch.py` | Loss giảm từ `0.2749` (epoch 0) xuống `0.0006` (epoch 5000)<br>Dự đoán XOR: `[0.02, 0.98, 0.98, 0.03]` | Thêm lớp ẩn (MLP) giúp giải quyết triệt để bài toán XOR. |
| 11 | `11_moons.py` | Logistic: train `0.854` / test `0.908`<br>k-NN (`k=5`): train `0.929` / test `0.950`<br>Cây (`depth=4`): train `0.904` / test `0.908`<br>MLP `(16,16)`: train `0.925` / test `0.942` | Trên dữ liệu phi tuyến (moons), k-NN và MLP cho độ chính xác kiểm thử tốt hơn Logistic và cây nông. |
| 12 | `12_digits.py` | Dữ liệu: `1797` mẫu, `64` đặc trưng, `10` lớp<br>Train acc: `1.0` \| Test acc: `0.976` | Mô hình đạt độ chính xác cao khi nhận dạng chữ số viết tay. |
| 13 | `13_conv.py` | Ảnh đầu vào `(8, 8)` → bản đồ đặc trưng `(6, 6)` | Phép tích chập (không padding, stride 1) thu gọn kích thước từ 8×8 xuống 6×6 và làm nổi bật các cạnh/đặc trưng. |
| 14 | `14_regularization.py` | Không điều chuẩn: train `0.906` / test `0.850`<br>Weight decay (`alpha=1`): train `0.883` / test `0.858`<br>Early stopping: train `0.778` / test `0.800` | Weight decay giúp giảm chênh lệch train–test và nâng độ chính xác kiểm thử (`0.850` → `0.858`); Early stopping trong cấu hình này dừng hơi sớm nên hơi underfit. |

---

## 4. Kết luận
Toàn bộ 14/14 tệp mã nguồn đã được thực thi thành công trên máy cục bộ và lưu trữ đầy đủ cùng dữ liệu đầu vào trên repository GitHub: `https://github.com/yoon-21/week7-ai`.
