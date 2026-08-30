# Đánh giá TACVU2 trên training_set — seq2seq vs transformer


## 1. Bộ chấm điểm

| File | Vai trò |
|---|---|
| `teds_metric.py` | TEDS (Tree-Edit-Distance-based Similarity) của PubTabNet, rút gọn. Chỉ là thư viện: `TEDS(structure_only=False).evaluate(pred_html, true_html)` |
| `evaluate_train.py` | Chấm một thư mục Markdown dự đoán với nhãn `data/training_set/labels/`. Chuyển marker `[[H]]`/`[[V]]` sang `<td colspan/rowspan>` rồi gọi TEDS, kèm các chỉ số phụ |
| Mục 9 trong notebook | Bản gộp của hai file trên, tên hàm có tiền tố `eval_` để không đè `parse_markdown` ở mục 3 |


## 2. Kết quả trên toàn bộ 1100 tài liệu training_set

| Chỉ số | `improve_1` (**vgg_transformer**) | `improve_1_seq2seq` (**vgg_seq2seq**) | Chênh |
|---|---|---|---|
| **TEDS (ALL)** | **60,53%** | 54,99% | **+5,54** |
| cell-exact | **85,16%** | 78,75% | +6,41 |
| char-sim | **92,59%** | 85,31% | +7,28 |
| complete (khớp tuyệt đối) | **1,64%** | 0,00% | +1,64 |
| table-count | 74,64% | 74,64% | 0 |
| shape | 61,91% | 61,91% | 0 |
| merge\|shape | 96,18% | 96,18% | 0 |
| bold-F1 | 53,01% | 53,01% | 0 |

TEDS theo mức khó:

| Mức | transformer | seq2seq | shape đúng | Ghi chú |
|---|---|---|---|---|
| M1 (325) | **97,90%** | 86,63% | 100% | chênh lệch lớn nhất |
| M2 (330) | **95,49%** | 88,46% | 100% | |
| M3 (280) | 10,39% | 10,00% | 9,29% | hỏng vì cấu trúc, không phải OCR |
| M4 (165) | 2,11% | 2,11% | 0,00% | hỏng hoàn toàn về cấu trúc |

Thời gian sinh dự đoán 1100 tài liệu: seq2seq **578s**, transformer **1577s** (transformer chạy
đồng thời với bước chấm điểm của notebook kia nên con số này là chặn trên; ngoài ra batch của
seq2seq là 512 còn transformer là 256).

---

## 3. Vì sao hai kết quả khác nhau

### 3.1 Hai notebook chỉ khác đúng một biến

Toàn bộ cell tiện ích, dò lưới, ghép ô, sinh Markdown và đóng gói là **giống hệt nhau**. Khác biệt
duy nhất là mục 6:

```python
VIETOCR_CONFIG = 'vgg_transformer'  # improve_1,          batch 256
VIETOCR_CONFIG = 'vgg_seq2seq'      # improve_1_seq2seq,  batch 512
```

Cả hai đều dùng **VGG19-bn** làm backbone thị giác; chỉ phần sinh chuỗi khác nhau:
`vgg_seq2seq` = BiGRU encoder + attention + GRU decoder, `vgg_transformer` = decoder Transformer.

### 3.2 Hệ quả: chênh lệch nằm hoàn toàn ở nội dung ô

Đối chiếu trực tiếp hai bộ dự đoán:

```
tài liệu khác nhau về cấu trúc (shape/merge): 0/1100
ô có text khác nhau: 16.712 / 83.416 (20,03%)
  chỉ transformer đúng: 8.071 | chỉ seq2seq đúng: 2.697 | cả hai sai: 5.944
```

Không một tài liệu nào lệch nhau về số bảng, kích thước bảng hay vị trí `[[H]]`/`[[V]]` — đúng như
kỳ vọng, vì cấu trúc do OpenCV dò lưới quyết định chứ không phải OCR. Vì vậy `shape`,
`merge|shape`, `table-count` và `bold-F1` giống nhau tuyệt đối; chỉ `TEDS`, `cell-exact` và
`char-sim` chênh.

### 3.3 Nguyên nhân gốc: seq2seq sinh chuỗi lặp trên crop ngắn

Thống kê dưới đây tính trên 74.252 ô có nội dung thật (bỏ ô rỗng và ô marker):

| | seq2seq | transformer |
|---|---|---|
| ô dài bất thường (≥ 2× độ dài nhãn) | **10,11%** (7.507 ô) | 1,81% (1.341 ô) |
| tài liệu dính ít nhất một ô như vậy | **682/1100** | — |
| độ dài trung bình mỗi ô (nhãn = 7,0 ký tự) | 8,8 | 7,4 |

Ví dụ thật (nhãn | seq2seq | transformer):

```
'17'      | '1700000001000'                             | '17'
'7,54'    | '7755400000000'                             | '7,54'
'**COD**' | '**CONDICADING**'                           | '**COD**'
'Tốt'     | 'Tốt chong chong chong chong chong chong'   | 'Tốt'
```

Đây là lỗi *repetition/looping* kinh điển của decoder hồi quy: ô trong bảng thường chỉ dài 1–7 ký
tự, sau khi đọc hết nội dung decoder không phát token kết thúc mà lặp lại token cuối cho đến giới
hạn độ dài. Beam search đã tắt (`config['predictor']['beamsearch'] = False`) nên không có cơ chế
nào chặn lại. Transformer decoder nhìn toàn bộ chuỗi qua self-attention nên dừng đúng chỗ hơn.

Lỗi này phá TEDS nặng gấp đôi mức nhìn thấy ở `cell-exact`: TEDS dùng khoảng cách Levenshtein
chuẩn hoá giữa nội dung hai ô, nên `'17'` → `'1700000001000'` không chỉ sai mà còn sai với biên độ
lớn (11/13 ký tự thừa), trong khi một lỗi dấu tiếng Việt chỉ tốn 1 ký tự.

### 3.4 Đổi lại, transformer sai kiểu khác — nhưng nhẹ hơn

2.697 ô seq2seq đúng mà transformer sai chủ yếu là lỗi hoa/thường và dấu tiếng Việt, thỉnh thoảng
mất chữ số đầu:

```
'Điểm bán phía Bắc' | transformer: 'Điểm bán phía bắc'
'Khách nội địa'     | transformer: 'Khách nội dịa'
'4.038'             | transformer: '038'
'Hà Nội'            | transformer: 'HÀ NỘI'
```

Mỗi lỗi này lệch 1–2 ký tự nên tổn thất TEDS nhỏ hơn nhiều so với chuỗi lặp của seq2seq. Đó là lý
do transformer thắng ở cả `cell-exact` (+6,41) lẫn `char-sim` (+7,28), và thắng đậm hơn ở `char-sim`.

---

## 4. Ảnh hưởng

### 4.1 Tới điểm nộp bài

Theo ghi chú trong code mục 7 (`Public/private records omit difficulty and contain only M1/M2`),
hai split thi chỉ gồm **M1 và M2** — đúng hai mức mà chênh lệch lớn nhất (M1: 86,63% → 97,90%;
M2: 88,46% → 95,49%). Manifest của `public_test`/`private_test` chỉ có `id`, `image_paths`,
`page_count`, `split` nên không kiểm chứng trực tiếp được mức khó; phân bố số trang thì khớp:
private_test 74/80 tài liệu một trang, 6 tài liệu hai trang.

Nếu điểm thi tính TEDS trên M1/M2, đổi từ seq2seq sang transformer đáng giá **khoảng +7 (M2) đến
+11 (M1) điểm phần trăm**, trung bình ~9 nếu tỉ lệ M1/M2 tương đương training_set — lớn hơn nhiều
so với con số +5,54 của cột ALL (cột ALL bị M3/M4 kéo xuống, mà M3/M4 không có trong bài nộp).

**Kết luận: bài nộp nên dùng `vgg_transformer`.** Thư mục `runs/predictions_private_test/` và
`runs/submission_private_test.zip` hiện đang là bản **seq2seq** — cần chạy lại mục 7 và mục 8 của
`baseline_TACVU2_improve_1.ipynb` (`SPLIT = 'private_test'`) để thay bằng bản transformer.


### 4.2 Chi phí

Transformer chậm hơn khoảng 2–2,7× và phải giảm batch từ 512 xuống 256 (trọng số 152 MB so với
90 MB). Với 80 tài liệu private_test thì chênh lệch chỉ vài phút — không đáng kể so với mức tăng điểm.

### 4.3 Nếu vẫn muốn dùng seq2seq

Lỗi chuỗi lặp có thể giảm mà không đổi kiến trúc: bật lại beam search, hoặc chặn độ dài sinh ra
theo chiều rộng crop, hoặc hậu xử lý cắt đuôi lặp. Chưa thử nghiệm nào trong số này được thực hiện
ở đây.
