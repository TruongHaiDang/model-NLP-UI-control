# Download dataset

```bash
pip install -U huggingface_hub
```

## Tải Mind2Web:
```bash
hf download osunlp/Mind2Web --repo-type dataset --local-dir ./datasets/Mind2Web
```

## Tải RICO-SCA:
```bash
hf download bevaya/RICO-SCA --repo-type dataset --local-dir ./datasets/RICO-SCA
```

## Phân tích và làm sạch dữ liệu grounding

Dùng Python 3.10+ trên Linux/macOS. Hai lệnh đọc JSONL theo dòng và lưu chỉ mục, thống kê tích lũy cùng vị trí đọc trong SQLite.

```bash
python -m pip install -r requirements.txt

# Phân tích toàn bộ và ghi reports/dataset_analysis/analysis.json
python analyze_dataset.py --input datasets/unified --output reports/dataset_analysis

# Làm sạch toàn bộ và ghi bốn split, metadata.json, statistics.json
python clean_dataset.py --input datasets/unified --output datasets/cleaned --config dataset_cleaning_config.json
```

Dùng một thư mục mới hoặc trống cho mỗi lần chạy mới. Giữ `checkpoint.sqlite3` và các file trong thư mục đầu ra khi cần tiếp tục. Chạy lại lệnh cũ với `--resume` và giữ nguyên đầu vào, đầu ra, cấu hình, `--limit` và `--seed`. Có thể thay đổi `--batch-size`.

```bash
python analyze_dataset.py --input datasets/unified --output reports/dataset_analysis --resume
python clean_dataset.py --input datasets/unified --output datasets/cleaned --config dataset_cleaning_config.json --resume
```

Batch mặc định gồm tối đa 128 dòng. Khi làm sạch, pipeline flush và đồng bộ JSONL trước khi commit checkpoint. Resume seek tới byte đầu vào đã commit, cắt phần JSONL chưa commit và chạy lại tối đa batch đang dở. Output có thể chứa dữ liệu một phần trong lúc chạy. Đọc báo cáo và dùng dataset sau khi lệnh kết thúc thành công. Cần chỗ trống cho cả JSONL đầu ra và chỉ mục SQLite.

### Chạy giới hạn và kiểm thử

`--limit N` đọc tối đa N dòng vật lý đầu tiên của **mỗi split**, bao gồm dòng lỗi. Kết quả ghi số dòng và số byte JSONL đã tiêu thụ. Cùng input, cấu hình và giới hạn sẽ cho kết quả xác định. `--seed` được ghi trong báo cáo và checkpoint, thứ tự prefix cố định. Dữ liệu gốc ghi Mind2Web trước RICO-SCA, nên prefix của `train` và `validation` có thể chỉ chứa Mind2Web.

```bash
python analyze_dataset.py --limit 100 --seed 3 --output reports/dataset_analysis_preview
python clean_dataset.py --input datasets/unified --output datasets/cleaned_preview \
  --config dataset_cleaning_config.json --limit 100
python tests/check_dataset_pipeline.py --output reports/dataset_pipeline_tests/run-local
```

Bài kiểm thử tạo fixture riêng từ 50 dòng đầu và 50 dòng cuối cho mỗi split hỗn hợp, 100 dòng đầu cho mỗi split test. Fixture, log, checkpoint và kết quả đều nằm dưới `--output` của bài kiểm thử. Chọn thư mục mới khi chạy lại.

### Quy tắc làm sạch

| Quy tắc | Mặc định |
|---|---|
| Unicode và khoảng trắng | NFC và gộp khoảng trắng trong query, text và label. Giữ identifier và dữ liệu provenance gốc. |
| Role | Chuẩn hóa chữ thường và các alias đã khai báo trong `ROLE_MAP`. Role trống dùng `generic`. Role riêng của nguồn được giữ nếu chưa có ánh xạ. |
| Element và cờ trạng thái | Bỏ entry sai kiểu hoặc thiếu ID hợp lệ. Text, label sai kiểu thành chuỗi rỗng, cờ sai kiểu thành `null`, attributes sai kiểu thành object rỗng. Giữ element không clickable, disabled, không có text hoặc label. |
| Hình học | Kiểm tra riêng `bbox` và `bbox_px` theo xyxy hữu hạn và có diện tích dương. Đổi box lỗi thành `null`. Giữ tọa độ ngoài [0, 1], nguồn, loại frame và đơn vị gốc. |
| Target và cây UI | Loại sample nếu target thiếu, không tồn tại hoặc một target ID trỏ đến nhiều bản ghi khác nhau. Gộp element giống hệt và cùng ID. ID element xung đột làm sample bị loại. Khi bỏ node, nối con vào tổ tiên gần nhất còn lại nếu xác định được, nếu không dùng `null`. Sửa cạnh tạo chu trình theo thứ tự context. |
| Web query | Dùng mẫu tiếng Anh cho CLICK, TYPE, SELECT khi action representation khớp với `operation.op` và giá trị TYPE/SELECT khớp provenance. Dùng mô tả và role/tag trong action representation, lưu câu cũ vào `provenance.original_query`. Giữ nguyên nội dung sau bước chuẩn hóa và ghi cảnh báo cho mẫu thiếu mô tả hoặc không khớp. |
| Visibility và context lớn | Giữ node ẩn theo mặc định. Có thể bật `drop_hidden_non_targets` cho node ẩn tường minh, target luôn được giữ. `warn_context_size_above` là ngưỡng cảnh báo do người dùng chọn. Context giữ nguyên thứ tự và có thể giữ toàn bộ độ dài. |
| Duplicate và leakage | So query, context có thứ tự, coordinate frame và vị trí target trong cùng source. ID nội bộ được biểu diễn bằng vị trí, quan hệ cha–con vẫn tham gia so khớp. Trong cùng split giữ lần đầu. Khi trùng giữa split ưu tiên official test, rồi validation, rồi train. Kiểm tra trước và sau làm sạch. |
| Xung đột nhãn | Báo cáo query và context giống nhau nhưng có vị trí target khác nhau. Giữ các nhãn hiện có. ID sample lặp trong cùng split được loại sau bản ghi hợp lệ đầu tiên, ID lặp giữa split với đầu vào khác được ghi cảnh báo. |

`--config` nhận object JSON chỉ chứa các khóa được liệt kê trong [dataset_cleaning_config.json](dataset_cleaning_config.json). Tắt sửa box lỗi, bỏ element lỗi hay gộp element cùng ID sẽ khiến sample chứa lỗi tương ứng bị loại để giữ schema hợp lệ. Tắt dedup nội bộ hoặc xử lý trùng giữa split sẽ giữ các bản ghi có ID hợp lệ đáp ứng các kiểm tra còn lại.

### Đọc báo cáo

- `analysis.json` chứa histogram và tóm tắt theo split/source, cùng số mẫu trùng và nhóm xung đột target. Độ dài tính theo ký tự Unicode và token tách bằng khoảng trắng. Median dùng hai hạng giữa. P90/P95/P99 dùng nearest rank. Visibility thiếu tín hiệu tường minh được tính là `unknown`.
- `split_pairs` đếm khóa giao nhau theo từng cặp split. `same_inputs_same_target` là giao của chữ ký mẫu theo tiêu chí trên. `sample_id`, `raw` và `group` là các phép đếm riêng. Website xuất hiện ở nhiều official split chỉ là thông tin nhóm. Kiểm tra dùng so khớp chính xác theo dấu vân tay và giữ khác biệt về thứ tự context, từ ngữ và hình học giữa các nguồn. Các biến thể gần giống nằm ngoài phạm vi của kiểm tra này.
- `statistics.json` chứa số mẫu và số element trước/sau theo nhóm, nguyên nhân loại mẫu, lý do bỏ element trong mẫu giữ lại, số sửa chữa và số cảnh báo. Dòng JSON lỗi thuộc source `unknown` và không có số element đọc được.
- Giữ `provenance` để truy vết. Khi huấn luyện, chỉ đưa query và feature context được chọn vào encoder. `target_id` là nhãn pointer. `provenance` có thể chứa `positive_ids` hoặc `target_bbox`.

Kết quả smoke test có trong [báo cáo kiểm thử](reports/dataset_pipeline_tests/README.md).

## Dịch query sang tiếng Việt

Chạy từ thư mục gốc của repo. Script tự chọn CUDA nếu có, hoặc dùng CPU. Lần đầu chạy với query tự do, script tải trọng số VinAI Translate. Sau đó, quá trình dịch chạy cục bộ.

```bash
python -m pip install 'torch>=2.6' 'transformers>=4.48,<5' sentencepiece tqdm
python translate_dataset.py --input datasets/final --output datasets/final_vi
```

Script dịch trường `query` của cả bốn split, đặt `language` thành `vi` cho các dòng đã dịch và tạo liên kết tới `contexts.sqlite` gốc. Các mẫu thao tác web giữ nguyên nhãn giao diện và giá trị nhập hoặc chọn. Query tự do được dịch bằng [VinAI Translate English-to-Vietnamese v2](https://huggingface.co/vinai/vinai-translate-en2vi-v2).

Để thử dịch 20 query trên split mobile trước khi chạy toàn bộ:

```bash
python translate_dataset.py --input datasets/final/test_mobile.jsonl --output datasets/final_vi_preview --limit 20
```
