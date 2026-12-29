# Đánh giá chất lượng gạo bằng xử lý ảnh

Đồ án nhận ảnh chụp các hạt gạo trên nền đen, đếm số hạt, đo từng hạt rồi xếp vào một trong ba loại là Tốt, Vỡ hoặc Không xác định. Nhóm chỉ dùng các thuật toán xử lý ảnh và luật if-else, không dùng học máy.

## 1. Cách chạy

Máy cần có Python 3.11. Lần đầu chạy thì cài thư viện:

```powershell
pip install numpy pandas opencv-python matplotlib scikit-image streamlit
```

Sau đó mở terminal ở thư mục gốc của dự án và gõ:

```powershell
python -B -m streamlit run demo/app.py --server.address 127.0.0.1
```

Mở trình duyệt và vào địa chỉ http://127.0.0.1:8501. Muốn dừng thì nhấn `Ctrl+C` trong terminal.

## 2. Các thư mục

```text
rice-quality-assessment-main/
├── HUONG_DAN.md              File này
├── raw_dataset/              Ảnh chỉ có một loại hạt
│   ├── Tot/                  Hạt nguyên: nguyen_1, test_nguyen
│   └── Vo/                   Hạt vỡ: vo_1, test_vo
├── batch_dataset/            Ảnh trộn test_tron đến test_tron8, 15 ảnh picCacloaigao
└── demo/
    ├── app.py                Giao diện web
    ├── rice_pipeline.py      Tham số và các hàm xử lý ảnh
    ├── notebooks/            3 notebook trình bày từng bước
    └── results/              Bảng số liệu và báo cáo
```

Ảnh được chia làm ba nhóm:

| Nhóm | Ảnh | Dùng để làm gì |
|---|---|---|
| Ảnh mẫu (reference) | `nguyen_1`, `vo_1` | Lấy chiều dài chuẩn và chọn ngưỡng |
| Ảnh kiểm thử (test) | `test_nguyen`, `test_vo`, `test_tron`, `test_tron2` đến `test_tron8` | Xem máy làm đúng đến đâu, không dùng để chọn ngưỡng |
| Ảnh minh họa (batch) | `picCacloaigao (...)` | Chạy thử phần đếm hạt |

Trong 15 ảnh `picCacloaigao` có ảnh 13 và 15 bị trùng với ảnh khác nên chương trình bỏ qua, chỉ dùng 13 ảnh.

## 3. Các bước xử lý

1. Thu nhỏ ảnh, chuyển sang ảnh xám và làm mờ bằng Gaussian để bớt nhiễu.
2. Dùng Top-Hat để giảm ảnh hưởng của nền loang sáng, rồi dùng Otsu để tách hạt khỏi nền. Sau đó làm sạch bằng Opening và Closing, nếu có đồng xu thì bỏ ra.
3. Dùng Connected Components để tìm từng hạt. Nếu có hạt dính nhau thì tách bằng Watershed.
4. Đo chiều dài, chiều rộng, diện tích, chu vi, độ tròn và màu của từng hạt.
5. Xếp loại từng hạt.
6. Đếm số hạt mỗi loại, so với số nhóm tự đếm và viết báo cáo.

Để xếp loại, chương trình lấy chiều dài của hạt chia cho chiều dài chuẩn, kết quả gọi là `length_ratio`. Chiều dài chuẩn là trung vị chiều dài các hạt trong ảnh `nguyen_1`.

| `length_ratio` | Hình dạng | Xếp loại |
|---|---|---|
| Từ 0,85 trở lên | Nguyên | Tốt |
| Dưới 0,80 | Vỡ | Vỡ |
| Từ 0,80 đến dưới 0,85 | Không xác định | Không xác định |

Nhóm chọn hai mốc này khi xem biểu đồ của ảnh mẫu (notebook Buổi 2, mục 6). Trên biểu đồ, hạt vỡ và hạt nguyên tách thành hai nhóm, hai mốc nằm ở khoảng trống giữa hai nhóm đó.

Hạt chạm mép ảnh luôn là Không xác định vì không đo được hết chiều dài. Chương trình có đo màu nhưng không xếp loại theo màu.

## 4. Cách dùng app

Để xem ảnh có sẵn, chọn "Ảnh trong dự án" rồi chọn một ảnh trong danh sách. Ảnh `test_tron` hiện lên đầu tiên.

Để thử ảnh mới, chọn "Tải ảnh lên" và đưa vào ảnh JPG hoặc PNG. Nên chụp thẳng từ trên xuống, trên nền đen và để các hạt rời nhau. Nếu ảnh chụp cùng độ cao và cùng loại gạo với ảnh `nguyen_1` thì tích vào ô xác nhận bên dưới. Nếu không tích, app vẫn đếm được số hạt nhưng không phân loại nguyên, vỡ.

App hiện số hạt, tỷ lệ từng loại, ảnh đã khoanh viền, ảnh của từng bước xử lý và bảng số liệu. Có nút để tải bảng về dạng CSV.

| Màu viền | Loại |
|---|---|
| Xanh lá | Tốt |
| Đỏ | Vỡ |
| Xanh lơ | Không xác định |

Có thể chỉnh ngưỡng ở thanh bên trái để xem thử, việc này không làm thay đổi code.

## 5. Cách chạy notebook

Mở file trong `demo/notebooks/` bằng VS Code hoặc Jupyter rồi bấm Run All. Các ô phải chạy lần lượt từ trên xuống, nếu chỉ chạy một ô ở giữa thì sẽ báo lỗi thiếu hàm. Ba notebook không phụ thuộc nhau nên mở file nào trước cũng được.

| Notebook | Nội dung | File tạo ra |
|---|---|---|
| [Buổi 1](demo/notebooks/Buoi_1_Tien_xu_ly_va_phan_doan.ipynb) | Tiền xử lý, tách và đánh số từng hạt | Không có |
| [Buổi 2](demo/notebooks/Buoi_2_Dac_trung_va_phan_loai.ipynb) | Đo hạt, xem biểu đồ chọn ngưỡng, xếp loại | `features.csv` |
| [Buổi 3](demo/notebooks/Buoi_3_Thong_ke_Kiem_thu_Bao_cao.ipynb) | Thống kê, đánh giá, thử bỏ từng bước, viết báo cáo | `features.csv` (giống Buổi 2), `statistics.csv`, `evaluation.csv`, `BAO_CAO.md` |

Mỗi lần chạy lại Buổi 2 hoặc Buổi 3, các file kết quả cũ sẽ bị ghi đè.

## 6. Kết quả

| Ảnh kiểm thử | Nhóm đếm | Máy đếm và xếp loại |
|---|---|---|
| `test_nguyen` | 38 nguyên | 38 nguyên |
| `test_vo` | 36 vỡ | 36 vỡ |
| `test_tron` | 36 nguyên, 17 vỡ | 35 nguyên, 17 vỡ, 1 không xác định |
| `test_tron2` đến `test_tron8` (cộng lại) | 609 nguyên, 218 vỡ (827 hạt) | 535 nguyên, 232 vỡ, 60 không xác định |

Ở 7 ảnh trộn cuối, máy nhận thiếu hạt nguyên. Nhóm nghĩ có hai nguyên nhân. Thứ nhất là hạt trông ngắn hơn ảnh mẫu, rõ nhất ở `test_tron2` đến `test_tron5`, hạt nguyên chỉ dài khoảng 41 đến 42 px so với 45,3 px, có thể do chụp không cùng độ cao. Thứ hai là có những hạt bị mẻ, chiều dài nằm gần hai mốc nên máy và người dễ xếp khác nhau.

Với ảnh trộn, nhóm chỉ so được tổng số hạt mỗi loại, không biết từng hạt đúng hay sai, nên không tính phần trăm chính xác.

Kết quả đầy đủ nằm trong [BAO_CAO.md](demo/results/BAO_CAO.md). Ngoài ra có ba file CSV:

- `features.csv` có mỗi dòng là một hạt, gồm số đo, màu và nhãn. Đơn vị đo là pixel.
- `statistics.csv` có mỗi dòng là một ảnh. Dòng `__ALL__` là tổng của cả nhóm ảnh.
- `evaluation.csv` ghi kết quả các lần kiểm tra. Chỗ nào ghi `not_evaluated` là chưa có số liệu để so, không phải 0 điểm.

## 7. Hạn chế

- Nhóm mới thử với ít ảnh, một loại gạo và một nền nên kết quả chưa đại diện cho thực tế.
- Chương trình chỉ xét nguyên hay vỡ, chưa đánh giá màu, hạt lép và tạp chất.
- Kết quả phụ thuộc vào độ cao chụp. Chụp cao hơn ảnh mẫu thì hạt nguyên có thể bị nhận thành Vỡ hoặc Không xác định.
- Hạt chỉ mẻ nhẹ, vẫn dài gần bằng hạt nguyên thì có thể bị nhận là hạt nguyên.
- Các ảnh `picCacloaigao` không có chiều dài chuẩn nên chỉ đếm được số hạt.

Nếu làm tiếp, nhóm sẽ cố định máy khi chụp, đặt thêm một vật đã biết kích thước vào ảnh và chụp thêm ảnh mẫu.

## 8. Khi muốn thay đổi

Muốn đổi ngưỡng hoặc tham số thì sửa phần `CONFIG` ở đầu file `demo/rice_pipeline.py` và ở ô tham số của cả 3 notebook, sau đó chạy lại Buổi 2 và Buổi 3.

Muốn thêm ảnh thì làm như sau:

1. Ảnh chỉ có hạt nguyên thì để vào `raw_dataset/Tot`, chỉ có hạt vỡ thì để vào `raw_dataset/Vo`, ảnh trộn thì để vào `batch_dataset`.
2. Ảnh dùng để kiểm thử phải đặt tên bắt đầu bằng `test_`.
3. Nếu ảnh chụp cùng độ cao và cùng loại gạo với `nguyen_1` thì thêm tên ảnh (không có đuôi file) vào `same_scale_images`.
4. Nếu đã đếm tay thì thêm tổng số hạt vào `manual_counts`. Với ảnh trộn thì thêm cả số hạt nguyên và vỡ vào `manual_shape_counts`.

## 9. Một số lỗi hay gặp

| Lỗi | Cách sửa |
|---|---|
| Không mở được trang web | Xem terminal còn chạy không và có gõ đúng địa chỉ không |
| Cổng 8501 đang bận | Thêm `--server.port 8502` vào cuối lệnh rồi vào `http://127.0.0.1:8502` |
| Báo thiếu thư viện | Chạy lại lệnh cài ở mục 1. Nếu dùng notebook thì xem đã chọn đúng Python chưa |
| Notebook báo `NameError` | Bấm Restart rồi Run All để chạy lại từ đầu |
| Tất cả hạt đều là Không xác định | Ảnh chưa có chiều dài chuẩn, xem lại mục 4 và mục 8 |
| Máy đếm nhiều hơn số hạt thật | Nền có sợi vải hoặc bị chói, nên chụp lại trên nền đen trơn và ánh sáng đều |
| Sửa `rice_pipeline.py` mà notebook không đổi | Notebook có phần tham số riêng nên phải sửa cả hai chỗ |
