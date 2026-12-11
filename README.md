# NLP UI grounding

The model selects one UI element from an ordered DOM or Android View Hierarchy using a natural language instruction. It supports Vietnamese instructions and English or Vietnamese UI text. The selected index is zero-based and maps to the original element ID. Inference returns one probability per candidate in its original order. Inputs are structured UI fields and text.

## Install and run

Use Python 3.10+ with PyTorch on Linux or macOS. From the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 train.py
python3 evaluate.py
python3 inspect_dataset.py
```

The first training run builds the role vocabulary and JSONL offset indices automatically. It loads the configured Hugging Face tokenizer and pretrained encoder, downloading files if absent from the local Hugging Face cache. Imports are side-effect free with respect to dataset processing and model loading. The final dataset and preparation scripts are preserved.

```text
datasets/final_vi/
├── contexts.sqlite
├── train.jsonl
├── validation.jsonl
├── test_web.jsonl
└── test_mobile.jsonl
```

Each example uses `query`, `context_id`, and `target_id`. The loader uses `context_id` to retrieve an ordered context by primary key from the read-only SQLite database. The target ID maps to an integer class index. Raw IDs, source, language, group, provenance, attributes, coordinate frame, pixel boxes, and targets stay outside the model inputs. Source and language are available to group evaluation results.

## Model and tensor shapes

| Stage | Shape | Operation |
|---|---|---|
| Query tokenization | `[B,Lq]` | Tokenize each instruction independently. |
| Candidate text tokenization | `[B,N,Le]` | Tokenize each candidate independently. |
| Shared text encoding | Query `[B,Lq,H]`, candidates `[B,N,H]` | A shared XLM-R backbone encodes queries and valid candidates. Mean pooling excludes candidate token padding. CLS pooling is also available. |
| Element feature projection | `[B,N,D]` | Concatenate pooled candidate text, role, geometry, clickable, and enabled embeddings. The default input is 848 dimensions and the default output is 256. |
| Optional hierarchy | `[B,N,D]` | Gather the direct parent from the original projected candidate embeddings. Add `sigmoid(Wg[child; parent] + bg) * (Wp parent + bp)` to the child. Roots and missing or padded parents contribute zero. This is one simultaneous update, with no traversal. |
| Context Self-Attention | `[B,N,D]` | Two post-normalization Transformer blocks use scaled dot-product attention with a broadcast key padding mask. |
| Cross-Attention | `[B,N,D]` | Candidate vectors attend to projected query tokens `[B,Lq,D]` as keys and values. The block uses a residual, dropout, and layer normalization. |
| Additive pointer | `[B,N]` | Score candidates with `vᵀ tanh(W_e h_i + W_q q + b)`, where `q` is the pooled projected query. Padded logits are negative infinity. |

Here `B` is the batch size, `N` is the largest context in the batch, `Lq` and `Le` are the padded token lengths, `H` comes from the backbone configuration, and `D` is the configured projection width. Training passes raw masked logits to cross-entropy. Inference applies softmax over candidates and takes the argmax. The model has a single selection head.

The collator emits int64 token IDs, roles, boolean category IDs, and parent indices. Geometry is float32 `[B,N,6]`; its order is `x1,y1,x2,y2,width,height`. Masks are boolean with true for valid entries. Targets are int64 `[B]`. Geometry remains relative to the original document or screen and can fall outside [0,1]. Missing, reversed, malformed, or non-finite boxes receive zeros with a false validity bit. The geometry MLP takes that bit as its seventh input. Roles reserve 0 for padding and 1 for unknown, with other IDs assigned by lexicographic order on the effective training split. Clickable and enabled use 0, 1, 2, and 3 for padding, unknown, false, and true. Parents are context indices with -1 for roots or absent IDs.

Candidate text uses `Text: … | Label: …`, omits empty fields and duplicate values, and tokenizes empty text with special tokens. Configurable sanitization removes recognized HTML markup and preserves comparisons and unknown angle-bracket strings. The pipeline reports numbers of truncated query and candidate sequences and total sequences seen. Disabling candidate text still encodes the query.

The default task layers have **2,390,368 + 32R trainable parameters**, where `R` is the vocabulary size including both reserved IDs. With the standard XLM-R base architecture and its 278,043,648 parameters, the frozen baseline has **280,434,016 + 32R total parameters**. Exact instantiated counts and checkpoint bytes are recorded in the run report.

## Configuration

[config.yaml](config.yaml) contains the defaults. Use `--config path/to/experiment.yaml` for an experiment. Partial YAML configurations inherit the root defaults. Paths are relative to the repository root unless absolute. The database and split filenames are relative to `dataset.root`.

| Section | Controls |
|---|---|
| `seed` | Python, NumPy, and PyTorch RNG seeding and sampler order. |
| `dataset` | Database and split paths, 64-token query/candidate limits, context-size limit, per-worker context cache, HTML sanitization, optional split prefixes, index and vocabulary paths. |
| `dataloader` | Batch size, worker count, pinning, persistent workers, shuffle, context-size packing windows, and budgets for padded element count and context-attention cost. |
| `model.text_encoder` | Backbone name, freezing, mean or CLS pooling, candidate encoding chunk size, gradient checkpointing. |
| `model.element_encoder` and `model.features` | Feature embedding dimensions, projection width, and feature inclusion. |
| `model.context_encoder`, `model.hierarchy`, `model.cross_attention`, `model.pointer_head` | Independent module switches, Transformer dimensions and dropout, additive pointer width. |
| `training` | Device, epochs, learning rates, weight decay, AdamW, scheduler and warmup, gradient clipping and accumulation, mixed precision, early stopping, resume checkpoint. |
| `evaluation` | Top-K settings, MRR, timing, and post-training test evaluation. |
| `checkpoint`, `logging`, `debug` | Output locations, checkpoint cadence and selection monitor, step log interval, CSV and TensorBoard toggles, anomaly detection. A checkpoint cadence of zero disables epoch snapshots. |
| `inspection` | Default inspection prefix and JSON report path. |

Defaults are provisional. Batch size 1, a frozen backbone, and text chunks of 32 provide a conservative starting point for large contexts. Accumulation over eight batches increases the number of samples per optimizer update. The limits on candidate counts and attention cost are initially null so the pipeline accepts any full context at configuration validation. The selected hardware still determines which contexts fit in memory.

## Training, evaluation, and restoration

The trainer sums each microbatch loss and divides accumulated gradients by the actual number of samples in the update, including a final incomplete group. Learning rate scheduling advances on optimizer updates. CUDA auto precision chooses BF16 when supported and FP16 with gradient scaling otherwise. CPU and MPS use float32 in auto mode. An explicit non-finite loss stops the run with sample metadata. FP16 gradient overflows are reported and reduce the loss scale.

The checkpoint and early stopping monitors use validation metrics. Best-checkpoint restoration occurs before separate web and mobile test evaluation. Logs are written to `runs/<run_id>/` with merged configuration, role mapping, JSONL history, optional CSV and TensorBoard data, and a final `evaluation.json`. Checkpoint aliases `best.pt`, `last.pt`, and `epoch_*.pt` use atomic publication. Best epoch snapshots stay available to historical resume points. Checkpoints include the model, backbone configuration, tokenizer files, vocabulary, optimizer, scheduler, precision scaler when applicable, epoch, step, monitor state, and RNG states.

Set `training.resume_from` to the desired checkpoint path and launch training with the same experiment configuration. An epoch-boundary resume creates a fresh run directory and requires the same data fingerprints, training schedule, preprocessing, model, and compatible precision. Keep checkpoint siblings available when moving a run that references its best epoch artifact. Resume reuses the configured total epoch horizon.

```bash
python3 train.py --config experiment.yaml
python3 evaluate.py --checkpoint checkpoints/RUN_ID/best.pt
python3 evaluate.py --checkpoint checkpoints/RUN_ID/epoch_005.pt --split test_web test_mobile --device cpu
```

Without `--checkpoint`, evaluation picks the most recently written `best.pt` under the configured checkpoint directory. It restores the saved tokenizer, vocabulary, and model configuration. The selected config supplies the runtime device and precision, and an explicit `--config` also supplies the dataset root for relocated data. Results are grouped by source, language, and context sizes 1–32, 33–128, 129–512, 513–2048, and 2049+. Top-K and MRR rank valid candidates only, with ties broken by original order. Metrics are sample-weighted. Latencies are milliseconds per sample normalized from batch timings. Model forward uses accelerator synchronization, input wait includes loader startup and input transfer, and end-to-end includes metrics and progress overhead. Pipeline overlap from loader prefetch can affect those measurements.

To score an ordered context from Python:

```python
from models.inference import GroundingPredictor

predictor = GroundingPredictor("checkpoints/RUN_ID/best.pt")
result = predictor.predict("Chọn Nhận hàng", [
    {"id": "pickup", "text": "Nhận hàng", "role": "button"},
    {"id": "delivery", "text": "Giao hàng", "role": "button"},
])
# result contains index, id, and probabilities in candidate order.
```

## Inspection

```bash
python3 inspect_dataset.py --limit 100 --output reports/preview.json
python3 inspect_dataset.py --full
```

By default, inspection reads up to 1,000 nonblank records from each split and writes `reports/grounding_inspection.json`. Full mode streams the four split files. The report includes split sample counts, unique referenced valid contexts, context size and token length histograms, role and flag frequencies, ratios for missing boxes and empty fields, parent/context/target reference checks, and raw HTML counts. Token lengths include tokenizer special tokens and use the same text representation before truncation. Context-level reports count each context once per split and once globally. The utility uses a temporary disk-backed set for context IDs. Reported percentiles use linear interpolation.

## Batching, memory, and ablations

- The byte-offset and element-count index is memory mapped. Each spawned worker opens its own JSONL handle and read-only SQLite connection and keeps a bounded least-recently-used cache of preprocessed contexts.
- A bounded window groups similarly sized contexts. The sampler checks `B*N` padded elements and `B*N*N` estimated context-attention cost. It reduces batch size when needed and raises with the sample/context IDs and required settings if one context exceeds a configured limit. Validation and test iteration are deterministic.
- Full-context Self-Attention remains quadratic in compute. PyTorch selects an available scaled dot-product attention backend. Peak memory depends on the accelerator, attention backend, and largest context. Smaller text chunks reduce temporary candidate text memory. A fine-tuned backbone retains activations across chunks until backward, so chunking alone cannot bound total activation memory. Gradient checkpointing trades computation for activation memory. The frozen backbone runs without gradients and with dropout disabled.
- Change `model.features.{text,role,bbox,clickable,enabled}` individually for feature ablations. Keep at least one element feature enabled. Toggle `model.hierarchy.enabled`, `model.context_encoder.enabled`, and `model.cross_attention.enabled` independently. Keep splits, metrics, and other settings comparable across runs.
- Candidates identical in the enabled features and their available hierarchy can tie. HTML detection is heuristic. Accelerator kernels, floating-point precision, and worker prefetch can affect reproducibility or timing. Full training, real-data accuracy, device-specific throughput, and the largest feasible context remain unmeasured.

## Source and verification

- `data/` contains index, vocabulary, preprocessing, dataset, collator, sampler, and loader code.
- `models/` contains the shared text encoder, feature and context encoders, hierarchy, cross-attention, pointer, and checkpoint-backed inference.
- `training/` contains training, metrics, scheduling, and checkpoint code. `utils/` handles configuration, devices, seeds, files, and logs.
- `tests/test_grounding.py` covers the synthetic data path, spawned DataLoader workers, masking, forward passes with a mock backbone, loss calculation, metrics, ablations, and checkpoint serialization. Run it with `python3 -m unittest discover -s tests -v`.

Verification completed with **22/22 synthetic tests passing** and successful Python syntax checks. The multiprocessing test used permission for the local tensor-sharing socket after the sandbox blocked it. Verification used four real records solely to confirm the schema. No training, backward passes, optimizer updates, pretrained downloads, dataset-wide inspection, or real-data evaluation were performed.

The existing dataset preparation documentation follows.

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
