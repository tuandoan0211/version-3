# Báo cáo đánh giá chất lượng gạo bằng xử lý ảnh

## 1. Dữ liệu

Nhóm em dùng tất cả 25 ảnh. Trong đó có 2 ảnh mẫu (reference) để chọn ngưỡng, 10 ảnh để kiểm thử (test) và 13 ảnh chỉ để chạy minh họa (batch). Chương trình tìm được tổng cộng 3837 hạt trên các ảnh này.

Ảnh mẫu và ảnh kiểm thử do nhóm em tự chụp trên nền đen. Trước khi chụp, nhóm em nhặt riêng hạt nguyên và hạt vỡ để có những ảnh chỉ chứa một loại hạt. Với ảnh trộn, nhóm em tự đếm số hạt mỗi loại để so với kết quả của máy. Khi tính toán, nhóm em coi các ảnh này được chụp cùng một độ cao chứ không đo lại từng ảnh.

Ảnh kiểm thử không được dùng để chọn ngưỡng. Nếu có hai ảnh giống hệt nhau thì chương trình chỉ lấy một ảnh.

## 2. Cách làm

1. Ảnh lớn được thu nhỏ nhưng vẫn giữ đúng tỷ lệ, sau đó chuyển sang ảnh xám và làm mờ bằng Gaussian. Ảnh màu được giữ lại để đo màu.
2. Nhóm em dùng Top-Hat để giảm ảnh hưởng của nền loang sáng, rồi dùng Otsu để tách hạt khỏi nền. Kết quả được làm sạch bằng Opening và Closing, nếu trong ảnh có đồng xu thì bỏ đồng xu đi.
3. Connected Components tìm ra từng vùng sáng. Vùng nào bị lõm thì có thể là các hạt dính nhau nên được tách tiếp bằng Watershed.
4. Với mỗi hạt, chương trình đo hình dạng theo đường viền và tính màu trung bình. Màu chỉ để tham khảo, không dùng để xếp loại.
5. Chiều dài chuẩn là trung vị chiều dài các hạt trong ảnh `nguyen_1`, bằng 45.3 px. Lấy chiều dài của một hạt chia cho số này thì được tỷ lệ `length_ratio`.
6. Hạt có `length_ratio` từ 0.85 trở lên là hạt nguyên và được xếp loại Tốt. Hạt dưới 0.80 là hạt vỡ. Hạt nằm giữa hai mốc, hạt chạm mép ảnh và hạt trong ảnh không có chiều dài chuẩn thì để là Không xác định.

Hai mốc này được nhóm em chọn sau khi xem biểu đồ của ảnh mẫu.

## 3. Kết quả đếm hạt

| Ảnh | Nhóm đếm | Máy đếm | Lệch |
|---|---|---|---|
| nguyen_1 | 42 | 42 | 0 |
| vo_1 | 39 | 39 | 0 |
| test_nguyen | 38 | 38 | 0 |
| test_vo | 36 | 36 | 0 |
| test_tron | 53 | 53 | 0 |
| test_tron2 | 96 | 96 | 0 |
| test_tron3 | 129 | 128 | -1 |
| test_tron4 | 114 | 114 | 0 |
| test_tron5 | 125 | 125 | 0 |
| test_tron6 | 124 | 125 | 1 |
| test_tron7 | 128 | 128 | 0 |
| test_tron8 | 111 | 111 | 0 |

Tính trên 10 ảnh kiểm thử, máy đếm lệch trung bình 0.20 hạt mỗi ảnh.

## 4. Kết quả phân loại nguyên, vỡ

Các chỉ số dưới đây tính trên 2 ảnh kiểm thử chỉ có một loại hạt, gồm 74 hạt. Accuracy là 100.0%, macro Precision là 100.0%, macro Recall là 100.0% và macro F1 là 100.0%. Hạt nào máy trả về Không xác định thì nhóm em tính là sai.

Trong bảng nhầm lẫn, mỗi hàng là loại thật và mỗi cột là loại máy đoán.

| Thật | Nguyên | Vỡ | Không xác định |
|---|---|---|---|
| Nguyên | 38 | 0 | 0 |
| Vỡ | 0 | 36 | 0 |

Với ảnh trộn, nhóm em chỉ có tổng số hạt mỗi loại nên chỉ so được tổng số, không biết từng hạt đúng hay sai.

| Ảnh | Loại | Nhóm đếm | Máy đếm |
|---|---|---|---|
| test_tron | Nguyên | 36 | 35 |
| test_tron | Vỡ | 17 | 17 |
| test_tron2 | Nguyên | 73 | 60 |
| test_tron2 | Vỡ | 23 | 29 |
| test_tron3 | Nguyên | 91 | 77 |
| test_tron3 | Vỡ | 38 | 40 |
| test_tron4 | Nguyên | 85 | 72 |
| test_tron4 | Vỡ | 29 | 28 |
| test_tron5 | Nguyên | 102 | 89 |
| test_tron5 | Vỡ | 23 | 25 |
| test_tron6 | Nguyên | 95 | 92 |
| test_tron6 | Vỡ | 29 | 28 |
| test_tron7 | Nguyên | 80 | 69 |
| test_tron7 | Vỡ | 48 | 51 |
| test_tron8 | Nguyên | 83 | 76 |
| test_tron8 | Vỡ | 28 | 31 |

## 5. Tỷ lệ từng loại trong mỗi ảnh (%)

| Tập | Ảnh | Số hạt | Tốt | Vỡ | Không xác định |
|---|---|---|---|---|---|
| reference | nguyen_1 | 42 | 100.0 | 0.0 | 0.0 |
| test | test_nguyen | 38 | 100.0 | 0.0 | 0.0 |
| test | test_vo | 36 | 0.0 | 100.0 | 0.0 |
| reference | vo_1 | 39 | 0.0 | 100.0 | 0.0 |
| batch | picCacloaigao (1) | 184 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (2) | 225 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (3) | 225 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (4) | 225 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (5) | 225 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (7) | 239 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (10) | 195 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (11) | 203 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (12) | 196 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (14) | 233 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (16) | 200 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (17) | 217 | 0.0 | 0.0 | 100.0 |
| batch | picCacloaigao (18) | 235 | 0.0 | 0.0 | 100.0 |
| test | test_tron2 | 96 | 62.5 | 30.2 | 7.3 |
| test | test_tron3 | 128 | 60.2 | 31.2 | 8.6 |
| test | test_tron4 | 114 | 63.2 | 24.6 | 12.3 |
| test | test_tron5 | 125 | 71.2 | 20.0 | 8.8 |
| test | test_tron6 | 125 | 73.6 | 22.4 | 4.0 |
| test | test_tron7 | 128 | 53.9 | 39.8 | 6.2 |
| test | test_tron8 | 111 | 68.5 | 27.9 | 3.6 |
| test | test_tron | 53 | 66.0 | 32.1 | 1.9 |

## 6. Thử bỏ từng bước xử lý

Để biết mỗi bước có cần thiết không, nhóm em thử bỏ lần lượt từng bước, các tham số khác giữ nguyên. Số trong bảng là số hạt máy đếm được trên các ảnh kiểm thử.

| Ảnh | Nhóm đếm | Đủ các bước | Bỏ Top-Hat | Bỏ Watershed | Bỏ Gaussian |
|---|---|---|---|---|---|
| test_nguyen | 38 | 38 | 64 | 38 | 83 |
| test_vo | 36 | 36 | 59 | 36 | 119 |
| test_tron2 | 96 | 96 | 96 | 96 | 96 |
| test_tron3 | 129 | 128 | 128 | 127 | 127 |
| test_tron4 | 114 | 114 | 114 | 114 | 114 |
| test_tron5 | 125 | 125 | 125 | 125 | 125 |
| test_tron6 | 124 | 125 | 124 | 123 | 123 |
| test_tron7 | 128 | 128 | 128 | 128 | 128 |
| test_tron8 | 111 | 111 | 111 | 111 | 111 |
| test_tron | 53 | 53 | 76 | 53 | 53 |
| **Lệch trung bình (hạt/ảnh)** |  | **0.2** | **7.3** | **0.3** | **13.1** |

## 7. Các kiểm tra khác

Kiểm tra dữ liệu đạt 200/200, kiểm tra app đạt 2/2. Các kiểm tra này chỉ cho thấy chương trình chạy không lỗi, chưa nói lên độ chính xác.

Nhóm em cũng thử làm ảnh tối đi, sáng lên và so số hạt khi có và không có Watershed.

| Ảnh | Phép thử | Giá trị | Ghi chú |
|---|---|---|---|
| test_nguyen | brightness_0.75_count | 38 | Chênh 0 hạt so với ảnh gốc. |
| test_nguyen | brightness_1.25_count | 38 | Chênh 0 hạt so với ảnh gốc. |
| test_nguyen | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_vo | brightness_0.75_count | 36 | Chênh 0 hạt so với ảnh gốc. |
| test_vo | brightness_1.25_count | 36 | Chênh 0 hạt so với ảnh gốc. |
| test_vo | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_tron2 | brightness_0.75_count | 96 | Chênh 0 hạt so với ảnh gốc. |
| test_tron2 | brightness_1.25_count | 96 | Chênh 0 hạt so với ảnh gốc. |
| test_tron2 | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_tron3 | brightness_0.75_count | 128 | Chênh 0 hạt so với ảnh gốc. |
| test_tron3 | brightness_1.25_count | 128 | Chênh 0 hạt so với ảnh gốc. |
| test_tron3 | watershed_count_difference | 1 | Số hạt tăng thêm nhờ Watershed. |
| test_tron4 | brightness_0.75_count | 114 | Chênh 0 hạt so với ảnh gốc. |
| test_tron4 | brightness_1.25_count | 114 | Chênh 0 hạt so với ảnh gốc. |
| test_tron4 | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_tron5 | brightness_0.75_count | 125 | Chênh 0 hạt so với ảnh gốc. |
| test_tron5 | brightness_1.25_count | 125 | Chênh 0 hạt so với ảnh gốc. |
| test_tron5 | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_tron6 | brightness_0.75_count | 125 | Chênh 0 hạt so với ảnh gốc. |
| test_tron6 | brightness_1.25_count | 125 | Chênh 0 hạt so với ảnh gốc. |
| test_tron6 | watershed_count_difference | 2 | Số hạt tăng thêm nhờ Watershed. |
| test_tron7 | brightness_0.75_count | 128 | Chênh 0 hạt so với ảnh gốc. |
| test_tron7 | brightness_1.25_count | 128 | Chênh 0 hạt so với ảnh gốc. |
| test_tron7 | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_tron8 | brightness_0.75_count | 111 | Chênh 0 hạt so với ảnh gốc. |
| test_tron8 | brightness_1.25_count | 111 | Chênh 0 hạt so với ảnh gốc. |
| test_tron8 | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |
| test_tron | brightness_0.75_count | 53 | Chênh 0 hạt so với ảnh gốc. |
| test_tron | brightness_1.25_count | 53 | Chênh 0 hạt so với ảnh gốc. |
| test_tron | watershed_count_difference | 0 | Số hạt tăng thêm nhờ Watershed. |

## 8. Hạn chế

- Nhóm em mới thử với ít ảnh, một loại gạo và một nền, nên kết quả chưa đại diện cho thực tế.
- Các chỉ số ở mục 4 chỉ tính trên ảnh có một loại hạt. Với ảnh trộn, số hạt từng loại vẫn còn lệch so với số nhóm em đếm.
- Phần lệch này có thể do độ cao chụp không đều, làm hạt trông ngắn hơn ảnh mẫu. Cũng có thể do một số hạt bị mẻ, chiều dài nằm gần hai mốc. Nếu làm tiếp, nhóm em sẽ cố định máy khi chụp, đặt thêm một vật đã biết kích thước vào ảnh và chụp thêm ảnh mẫu.
- Số hạt để so sánh là do nhóm em tự đếm, chưa có người ngoài kiểm tra lại.
- Chương trình chỉ dựa vào chiều dài, nên hạt mẻ nhẹ mà vẫn dài gần bằng hạt nguyên có thể bị nhận là hạt nguyên.
- Chiều dài chuẩn tính bằng pixel nên chỉ đúng khi chụp cùng độ cao. Các ảnh minh họa không có chiều dài chuẩn nên chỉ đếm được số hạt.
- Nhóm em chưa đánh giá màu hạt và hạt lép. Do chưa có mask chuẩn nên cũng chưa tính IoU và Dice.
