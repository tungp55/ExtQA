# BTL NLP: Hỏi đáp trích xuất tiếng Việt với ngữ cảnh dài

Bài tập lớn môn Xử lý ngôn ngữ tự nhiên. Chủ đề: **fine-tune Transformer cho Extractive Question Answering**,
bắt đầu từ đoạn văn ngắn (ViQuAD) rồi mở rộng sang tài liệu dài (VlogQA, ViQuAD-Long tự xây dựng).

Phần *encoder* dùng mô hình pretrained của `transformers`. Phần còn lại (đầu dự đoán span, hàm loss, vòng lặp
huấn luyện, hậu xử lý, metric, retrieval) viết bằng PyTorch thuần, **không dùng `Trainer` hay
`AutoModelForQuestionAnswering`**, để giải thích được từng bước.

## 1. Cấu trúc thư mục

```text
configs/            YAML cho từng thí nghiệm (train/, eval/, eda.yaml, build_viquad_long*.yaml)
src/extqa/
  config.py         đọc YAML thành dataclass, kiểm tra khóa sai, override --set a.b=c
  data/
    datasets.py       QAExample + loader ViQuAD2 (parquet), VlogQA/XQuAD/MLQA (SQuAD json), jsonl
    splits.py         chia dev theo nhóm (title), lấy mẫu phân tầng theo title (max_questions), tái lập theo seed
    window_encoder.py WindowEncoder: question+context -> các cửa sổ, kèm offset ký tự (tokenizer fast)
    phobert_adapter.py  PhoBERT: tách từ (pyvi) + tự tính offset (tokenizer chậm không có offset_mapping)
    features.py       QAFeatureBuilder (nhãn start/end, stride), QACollator, công thức số cửa sổ
    long_context.py   ViQuADLongBuilder: benchmark dài có kiểm soát (độ dài x vị trí đáp án)
    analysis.py       thống kê cho EDA
  models/span_qa.py   SpanQAModel = encoder + QAHead, loss, lưu/nạp safetensors; Longformer/BigBird: bội số độ dài, chọn kiểu attention
  models/bigbird_patch.py  sửa BigBird của Hugging Face: bỏ ma trận xác suất n x n, chạy được dưới autocast
  training/
    trainer.py        QATrainer (AMP, tích lũy gradient, warmup tuyến tính, resume)
    run_logger.py     RunLogger: thư mục run + train.log + metrics.jsonl + run.json + TensorBoard
    checkpoint.py     giữ đúng 2 checkpoint: last (resume) và best
  inference/
    span_decoder.py   logits -> span tốt nhất, gộp nhiều cửa sổ, điểm null
    retriever.py      BM25 (tự cài), DenseRetriever (tùy chọn)
    pipeline.py       LongDocQAPipeline: truncation / sliding window / retrieve / oracle / full
    bundle.py         thư mục mô hình hoàn chỉnh (trọng số + tokenizer + meta)
    service.py        QAService dùng chung cho infer.py và demo.py
  evaluation/
    metrics.py        EM/F1 chuẩn hóa tiếng Việt, HasAns/NoAns, chọn ngưỡng no-answer
    bootstrap.py      CI 95% (bootstrap) và bootstrap ghép cặp
    evaluator.py      Recall@K, coverage, latency P50/P95, VRAM; DevEvaluator cho trainer
    error_analysis.py phân loại lỗi (mất đáp án vs chọn sai span vs lệch biên)
    reporting.py      bảng Markdown, biểu đồ F1-latency
scripts/            eda.py train.py evaluate.py build_viquad_long.py export_model.py infer.py demo.py
                    summarize_runs.py prepare_data_vm.sh
tests/              pytest trên dữ liệu và tokenizer tổng hợp (không cần mạng, chạy CPU vài chục giây)
```

Dữ liệu (`data/`), các lần chạy (`runs/`) và checkpoint **không** nằm trong git (xem `.gitignore`).

## 2. Cài đặt

**Laptop (RTX 4060 hoặc CPU)**, chỉ cần để chạy thử và demo:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                      # bản CUDA phù hợp, hoặc bản CPU để chạy test
pip install -r requirements.txt
pip install -e . --no-deps
pip install gradio                     # chỉ cho demo web
pytest                                 # kiểm tra cài đặt
```

**Colab VM**: một lệnh `scripts/vm_setup.sh` (chạy sau khi đã mount Drive):

```bash
bash /content/drive/MyDrive/CaoHoc2026/BTL_NLP/code/scripts/vm_setup.sh            # cả 4 dataset
bash /content/drive/MyDrive/CaoHoc2026/BTL_NLP/code/scripts/vm_setup.sh viquad2-v1 # chỉ một số dataset
```

Script này: (1) copy code từ Drive sang `/content/work/btl_nlp`; (2) `git config core.fileMode false` (Drive không giữ quyền
file nên cây git sẽ báo "dirty" giả); (3) `pip install -r requirements.txt` **không cài lại torch** (torch hiện có được
ghim bằng file constraints), rồi `pip install -e . --no-deps`; (4) chạy `scripts/prepare_data_vm.sh` cho các dataset đã chọn.
Sau đó:

```bash
cd /content/work/btl_nlp
export EXTQA_RUNS_ROOT=/content/drive/MyDrive/CaoHoc2026/WORKSPACE/runs/btl_nlp   # nơi ghi runs (Drive)
export EXTQA_LOCAL_CKPT_DIR=/content/work/ckpt                                    # ổ VM, ghi checkpoint nhanh
```

`prepare_data_vm.sh` copy `data.tar` từ Drive sang **ổ của VM** (không qua máy của bạn), so sha256 với
`data.tar.sha256`, rồi giải nén. Chạy lại thì bỏ qua dataset đã giải nén đúng bản.

Đường dẫn dữ liệu và runs lấy theo thứ tự: tham số dòng lệnh (`--data-root`, `--output-root`) > biến môi trường
(`EXTQA_DATA_ROOT`, `EXTQA_RUNS_ROOT`) > giá trị trong config (mặc định `/content/work/data` nếu tồn tại, ngược lại `./data`).

## 3. Dữ liệu

| Dataset | Định dạng | Cách dùng trong code |
|---|---|---|
| `viquad2-v1` | parquet HF (`train`, `validation`) | `train`/`dev` chia từ train **theo `title`** (không trùng bài), `test` = validation chính thức (split test gốc không có đáp án) |
| `vlogqa-v1` | `train/dev/test.json`, **top level là một list** các bài (mỗi bài có một đoạn; thường không có `title`; `id` dạng `uit_01__<videoId>_<n>_<m>` nhưng **trùng nhau giữa các câu hỏi khác nhau**); file `all-v1-0.json` (gộp mọi split) không bao giờ được đọc | transcript rất dài (trung bình ~3.100 từ); khi có id trùng, mọi id được đổi thành `a<bài>-p<đoạn>-q<câu>-<id gốc>` (id gốc lưu ở `extra.original_id`); câu không có id được sinh `<dataset>:<split>-a<bài>-p<đoạn>-q<câu>` |
| `xquad-vi-v1`, `mlqa-vi-v1` | SQuAD json `{"data": [...]}` | chỉ để test chéo dataset |
| ViQuAD-Long | `jsonl` do `build_viquad_long.py` sinh ra | benchmark tổng hợp, có metadata độ dài và vị trí |

Mọi nguồn được đưa về `QAExample(id, title, context, question, answers[(text, start)], is_impossible, extra)`.
Sau khi nạp, loader so số lượng với số liệu đã biết của từng split (ví dụ VlogQA train 950 bài / 8.386 câu, ViQuAD2
validation 3.814 dòng / 19 title / 1.161 impossible, XQuAD-vi 48 bài / 1.190 câu, MLQA-vi dev 228 / 511 và test 2.454 / 5.495)
và **chỉ cảnh báo** trong log khi lệch (dữ liệu sai phiên bản), không dừng chương trình. Khi nạp, `answer_start` được kiểm tra: lệch thì sửa về lần xuất hiện gần nhất của đáp án, không tìm thấy thì bỏ.
Số liệu kiểm tra này nằm trong log và trong báo cáo EDA.

## 4. Chạy thí nghiệm

Mỗi lệnh tạo một thư mục `runs/YYYYMMDD-HHMMSS-<tên>/` mới (mục 5). Các cờ chung: `--output-root`, `--data-root`,
`--set khóa=giá_trị` (ví dụ `--set training.epochs=1`, `--set data.train.0.max_examples=500` để chạy thử nhanh).

| Nội dung (đề cương) | Lệnh |
|---|---|
| **Lab 1 EDA**: độ dài theo tokenizer, vị trí đáp án, tỉ lệ impossible, kiểm tra offset | `python scripts/eda.py --config configs/eda.yaml` |
| **B / E1** mBERT | `python scripts/train.py --config configs/train/b_viquad_mbert.yaml` |
| **B / E2** XLM-R base (backbone chính) | `python scripts/train.py --config configs/train/b_viquad_xlmr_base.yaml` |
| **B / E3** PhoBERT (cần `pyvi`) | `python scripts/train.py --config configs/train/b_viquad_phobert.yaml` |
| mmBERT (encoder dài), XLM-R large (tùy chọn) | `configs/train/b_viquad_mmbert.yaml`, `b_viquad_xlmr_large.yaml` |
| **VlogQA** fine-tune trực tiếp (thay cho ViNewsQA, xem mục 8) | `configs/train/vlogqa_xlmr_base.yaml` |
| **D / Lab 7** ViQuAD 2.0 có câu không trả lời | `configs/train/d_viquad2_xlmr_base_noans.yaml`, rồi `configs/eval/d_no_answer.yaml` |
| **Lab 3** sinh ViQuAD-Long | `python scripts/build_viquad_long.py --config configs/build_viquad_long.yaml` (thêm `build_viquad_long_hard.yaml` cho hard negative) |
| **Lab 4 / E6-E11** truncation, overlap 0/64/128/256, 256/128 | `python scripts/evaluate.py --config configs/eval/c_window_ablation.yaml --ckpt <run>/checkpoints/best` |
| **Lab 5 / E12-E17** exhaustive, BM25 top-1/3/5, dense, oracle | `python scripts/evaluate.py --config configs/eval/c_retrieval.yaml --ckpt ...` |
| Đọc nguyên tài liệu bằng encoder dài (mmBERT 2k/4k/8k) | `configs/eval/c_long_encoder.yaml` |
| **Encoder attention thưa, fine-tune trên VlogQA** (cùng dữ liệu, cửa sổ 4096/256, 2 epoch, batch hiệu dụng 16, seed 42 với mmBERT-4096) | `configs/train/vlogqa_longformer4096.yaml` (XLM-R Longformer), `vlogqa_bigbird4096.yaml` (BigBird, tham chiếu tiếng Anh), `vlogqa_phobert_longformer4096.yaml` (Longformer tiếng Việt, tùy chọn) |
| Đọc nguyên tài liệu bằng encoder attention thưa (4096 vị trí, không có `full_8192`) | `configs/eval/c_long_encoder_sparse.yaml` |
| **Lab 6 / E19-E22** Longformer 512...4096 trên ViQuAD-Long | `configs/train/lab6_longformer_4096.yaml --set features.max_length=1024`... (cần ViQuAD-Long train/dev) |
| Test chéo ViQuAD -> XQuAD-vi, MLQA-vi, VlogQA | `python scripts/evaluate.py --config configs/eval/cross_dataset.yaml --ckpt ...` |
| Latency / VRAM | `configs/eval/latency.yaml` (mỗi lần một câu hỏi, có warm-up) |
| **So sánh tốc độ suy luận mọi mô hình** (cùng câu hỏi, cùng GPU, một câu mỗi lần + thông lượng theo lô) | `python scripts/bench_inference.py --config configs/eval/speed_all.yaml --models-root <thư mục chứa các run>` (xem mục "Đo tốc độ suy luận") |
| Tổng hợp nhiều run (mean ± std qua seed 42, 123, 2026), vẽ đường loss/F1 | `python scripts/summarize_runs.py runs/*-b_viquad_xlmr_base --plot` |

Ghi chú:

* **Cùng một checkpoint** cho mọi chiến lược ở Lab 4-5, nên chênh lệch chỉ đến từ cách xử lý văn bản dài.
* Lab 4 dùng bootstrap theo bài (`bootstrap_by: title`) vì nhiều câu hỏi chung một tài liệu; log in
  `F1(A) - F1(B) = +x [CI 95%]` so với `baseline`. Bootstrap theo nhóm cảnh báo khi có ít hơn 10 nhóm.
* Lấy tập con khi đánh giá: dùng `max_questions` (cả câu hỏi cùng 12 biến thể, phân tầng theo title, `sample_seed`), ví dụ
  `--set data.test.0.max_questions=100`. **Không** dùng `max_examples` cho tập ViQuAD-Long: nó lấy N dòng đầu, mà file sắp theo bài
  nên chỉ phủ vài title (loader cảnh báo khi xảy ra). Nhóm C đã đặt sẵn: window ablation 300 câu (3.600 context), retrieval
  200 câu (2.400), long encoder 100 câu (1.200), latency 25 câu (300).
* GPU T4 hết VRAM: `--set training.batch_size=8 --set training.grad_accum_steps=2` (giữ batch hiệu dụng 16).
* `precision: auto` chỉ chọn **bf16 khi GPU có bf16 gốc (compute capability >= 8: L4, A100, RTX 40xx)**, ngược lại fp16 + GradScaler.
  PyTorch báo `is_bf16_supported()` là True cả trên T4 (cc 7.5) nhưng ở đó bf16 chỉ là giả lập: đo thực tế chậm hơn khoảng 4 lần
  và tốn VRAM gấp 1,8 lần. `run.json` ghi `bf16_supported` theo đúng tiêu chí này.
* Chạy dài trên VM: dùng hàng đợi (mục "Hàng đợi và chạy nền" bên dưới), hoặc
  `nohup python scripts/train.py ... > train.out 2>&1 &` rồi `tail -f runs/*/train.log`.

### Encoder attention thưa trên VlogQA (Longformer, BigBird, Longformer tiếng Việt)

Ba cấu hình huấn luyện có cùng dữ liệu, cửa sổ 4096 / bước 256, 2 epoch, batch hiệu dụng 16 (2 x 8) và seed 42 như `vlogqa_mmbert_long4096.yaml`
(một test trong `tests/test_config.py` kiểm tra điều đó); đánh giá dùng `configs/eval/c_long_encoder_sparse.yaml` (giống `c_long_encoder.yaml`
nhưng không có `full_8192`, vì Longformer/BigBird chỉ có 4096 vị trí). Trên GPU L4 (22 GB) thêm `--set training.gradient_checkpointing=false`
(nhanh hơn khoảng 30%, đỉnh VRAM 14 GB cho XLM-R Longformer và 13 GB cho BigBird; chỉ đổi tốc độ, không đổi kết quả). Hàng đợi mẫu:

```text
train --config configs/train/vlogqa_longformer4096.yaml --set training.gradient_checkpointing=false
evaluate --config configs/eval/c_long_encoder_sparse.yaml --ckpt $(ls -d /content/work/runs/*-vlogqa_longformer4096 | tail -1)/export --set run.name=c_long_encoder__vlogqa_longformer4096_v2
evaluate --config configs/eval/cross_dataset.yaml --ckpt $(ls -d /content/work/runs/*-vlogqa_longformer4096 | tail -1)/export --set run.name=cross_dataset__vlogqa_longformer4096
```

Tốc độ đo trên L4 (bf16, 4096 token, batch hiệu dụng 16): XLM-R Longformer 9.958 cửa sổ, 1,9 mẫu/s không checkpointing (1,4 có), 2 epoch khoảng 2,9 giờ;
BigBird 15.631 cửa sổ (tokenizer tiếng Anh cần nhiều cửa sổ hơn), 2,6 mẫu/s, 2 epoch khoảng 3,3 giờ; mmBERT-4096 tham chiếu 1,9 giờ.
Mỗi mô hình cộng thêm khoảng 25 phút cho đánh giá dev, test, export và export check, rồi khoảng 40 phút cho hai lần `evaluate`.

Kết quả đã đo (2026-12-08, L4, bf16, 2 epoch, seed 42, commit 02293d9; dòng PhoBERT Longformer: commit 3e488a4, không gradient checkpointing, 3,2 mẫu/s; test = checkpoint `best` fp32 sau huấn luyện, CI 95% bootstrap):

| Mô hình | Cửa sổ huấn luyện | Thời gian train | Dev F1 tốt nhất | vlogqa-test EM / F1 [CI] | viquad2-test EM / F1 |
|---|---|---|---|---|---|
| mmBERT-base 4096 (tham chiếu, `vlogqa_mmbert_long4096`) | 10.019 (627 bước/epoch) | 1,93 giờ (có checkpointing) | 73,99 | 53,77 / 75,96 [73,99; 77,88] | 46,10 / 71,52 |
| XLM-R Longformer 4096 | 9.958 (623 bước/epoch) | 3,03 giờ | 68,01 (epoch 1: 64,12) | 46,99 / 67,96 [65,60; 70,25] | 35,77 / 59,65 |
| BigBird (tiếng Anh) 4096 | 15.631 (977 bước/epoch) | 3,34 giờ | 27,67 (epoch 1: 21,86) | 12,90 / 27,12 [24,89; 29,30] | 4,71 / 19,62 |
| Longformer tiếng Việt (PhoBERT) 4096, `vlogqa_phobert_longformer4096` | 9.483 (593 bước/epoch) | 1,66 giờ | 68,12 (epoch 1: 60,47) | 44,63 / 68,38 [66,12; 70,56] | 31,13 / 54,43 |

BigBird thấp hơn nhiều: mô hình chỉ học tiếng Anh và từ vựng của nó cho khoảng 15% `<unk>` trên VlogQA (mục 8). Thí nghiệm này không tách riêng ảnh hưởng của attention thưa khỏi ảnh hưởng của tokenizer/tiền huấn luyện tiếng Anh.

**Longformer tiếng Việt** (`configs/train/vlogqa_phobert_longformer4096.yaml`, `bluenguyen/longformer-phobert-base-4096`; cần `pyvi`, đã có trong
`requirements.txt`): đã chạy 2 epoch trên L4 (2026-12-08, commit 3e488a4): 9.483 cửa sổ, 1.186 bước, 3,2 mẫu/s không gradient checkpointing (đỉnh VRAM 9,7 GB),
huấn luyện 1,66 giờ. Hàng đợi giống ba dòng trên, thay `vlogqa_longformer4096` bằng `vlogqa_phobert_longformer4096`. Mô hình có ít lượt tải (khoảng 50) và
không ghi giấy phép: ghi rõ trong báo cáo. Tài khoản Colab này chỉ mở được **2 phiên GPU cùng lúc** (phiên thứ ba bị từ chối "Allocation refused
(precondition failed)").

### Checkpoint: ghi cục bộ rồi copy nền lên Drive

Ghi file 3 GB thẳng vào mount Drive làm treo huấn luyện 30 giây đến vài phút mỗi lần (GPU vẫn bị tính tiền). Vì vậy:

* `--local-ckpt-dir /content/work/ckpt` (hoặc `$EXTQA_LOCAL_CKPT_DIR`, hoặc `training.local_checkpoint_dir`): checkpoint được ghi
  vào ổ VM trước, rồi một luồng nền copy sang thư mục run trên Drive. Mỗi lúc chỉ một lệnh copy chạy (không bao giờ hai bản
  copy của cùng một file song song); yêu cầu copy cũ chưa bắt đầu sẽ bị thay bằng bản mới hơn; file đích chỉ xuất hiện sau khi
  kiểm tra đủ số byte (ghi vào `*.copying` rồi đổi tên). Cuối run, `flush()` chờ mọi bản copy xong và kiểm tra kích thước
  trước khi tiến trình thoát.
* Khi resume, nếu bản trên ổ VM mới hơn bản trên Drive (VM còn sống) thì dùng bản VM; VM mới thì dùng bản trên Drive.
* `training.delete_last_checkpoint: true` (mặc định): sau khi run kết thúc thành công, xóa `checkpoints/last` (3,3 GB), giữ `best`
  và `export` (khoảng 1,7 GB cho XLM-R base thay vì 5 GB). Đặt `false` nếu muốn giữ để huấn luyện tiếp.
* `train_seconds`, throughput và ETA **không tính** thời gian đánh giá dev, ghi checkpoint và export; chúng được ghi riêng ở
  `eval_seconds`, `checkpoint_seconds` trong `train_summary.json`.
* Sau khi export, run đánh giá cả bản fp32 `best` và bản fp16 `export` trên cùng `training.export_check_examples` (mặc định 500)
  câu dev và ghi `EXPORT CHECK ...` vào `train.log` và `export_check.json` để biết export không làm mất chất lượng.

### Chế độ benchmark (đo tốc độ, không ghi gì)

```bash
python scripts/train.py --config configs/train/b_viquad_xlmr_base.yaml --no-checkpoint --set training.max_steps=200
```

`--no-checkpoint` (tương đương `training.save_checkpoints=false`) bỏ qua mọi thao tác ghi: không `last`, không `best`, không test cuối,
không export. Log, `metrics.jsonl` và `run.json` vẫn có. Dùng khi chỉ muốn đo throughput / VRAM của một cấu hình.

### Đo tốc độ suy luận của mọi mô hình (`scripts/bench_inference.py`)

So sánh công bằng: **cùng câu hỏi** (200 câu `vlogqa-test` có đáp án và 200 câu `viquad2-test` có đáp án, `max_questions` + `sample_seed: 42`, hash của danh sách id nằm
trong `inputs.json`; tùy chọn 25 câu x 12 biến thể ViQuAD-Long ở `configs/eval/speed_viquad_long.yaml`), **cùng GPU**, cùng giao thức, mô hình lấy từ thư mục `export/`
của từng run (fp16 trên đĩa; nạp lại theo độ chính xác `auto`: **bf16 trên L4, fp16 trên T4**, ghi trong `results.json`).

```bash
python scripts/bench_inference.py --config configs/eval/speed_all.yaml --models-root /content/work/models --set run.name=speed_all_l4
python scripts/bench_inference.py --config configs/eval/speed_viquad_long.yaml --models-root /content/work/models --set run.name=speed_viquad_long_l4
python scripts/summarize_speed.py --run L4=runs/<speed_all_l4> --run T4=runs/<speed_all_t4> --out speed_report.md   # hai GPU cạnh nhau
```

`--models-root` chứa `<run-id>/export` (cấu hình dùng mẫu `*-b_viquad_mbert/export`, lấy run mới nhất). Mỗi ô (mô hình x tập x chiến lược) ghi ngay `cells/*.json` và
`per_question/*.jsonl`; `--resume <thư mục run>` bỏ qua các ô đã xong, `--only-models "A,B"` chỉ chạy vài mô hình, `--report-only` dựng lại `results.md/json`.

* **Độ trễ, batch size 1**: một câu hỏi mỗi lần, sau khi khởi động (`warmup_examples`), đo P50/P95/trung bình **từ đầu đến cuối** (tách từ gồm PyVi cho PhoBERT, retrieval BM25,
  ghép cửa sổ, copy lên GPU, forward, copy về, giải mã span). Kèm: thời gian GPU của riêng `model.forward` (CUDA events), tách giai đoạn tokenize/retrieve/reader/decode, `pyvi_ms`
  (thời gian trong bộ tách từ), số cửa sổ và số token mô hình đọc mỗi câu, VRAM đỉnh (đã gồm trọng số), EM/F1 của chính các dự đoán đó.
* **Thông lượng theo lô**: cùng câu hỏi, 8 câu mỗi lượt và tối đa 32.768 token mỗi lần forward (`batched_*` trong config); chỉ trên các tập ghi ở `batched_datasets`.
* Số cửa sổ mỗi lần forward ở bước một-câu là `8192 // độ dài cửa sổ` (16 x 512, 2 x 4096, 1 x 8192), giống nhau cho mọi mô hình.
* **PhoBERT**: bộ nhớ đệm tách từ theo tài liệu bị tắt (`clear_encoder_cache`), nên mỗi câu hỏi trả giá tách từ cả tài liệu bằng PyVi (như khi người dùng đưa tài liệu mới). Adapter
  tách từ cả tài liệu rồi mới lấy cửa sổ đầu, nên chiến lược `truncation` của PhoBERT không rẻ hơn về PyVi.
* Chiến lược lấy cửa sổ đã dùng khi huấn luyện cho encoder ngắn (512/128; PhoBERT 256/64): `truncation`, `sliding`, `bm25_top3`; encoder dài: `windows_512_128`, `full_2048`,
  `full_4096`, `full_8192` (chỉ mmBERT-4096 có 8192 vị trí; mô hình khác ghi `n/a`). Hết bộ nhớ GPU ghi `OOM` và chạy tiếp.
* Độ trễ ở đây gồm cả phần CPU (tokenizer, BM25, PyVi, giải mã), nên phụ thuộc số CPU của máy: VM Colab T4 chỉ có 2 vCPU, L4 có 12. T4 chỉ là **đại diện thô** cho laptop RTX 4060 8 GB
  (kiến trúc, băng thông bộ nhớ và số CPU đều khác), không thay thế được một lần đo trên chính laptop đó.

Kết quả đã đo (2026-12-09, mã `b1ebfef`, 200 câu `vlogqa-test` có đáp án; F1 tính trên đúng 200 câu này nên không trùng số trên toàn tập test; P50 / P95 là mili giây một câu, "Q/s" = 1000 / thời gian trung bình
một câu, VRAM = đỉnh khi xử lý từng câu, đã gồm trọng số; L4 bf16 với 12 CPU, T4 fp16 với 2 CPU; không ô nào hết bộ nhớ):

| Mô hình (fine-tune trên VlogQA) | Chiến lược | F1 | L4 P50 / P95 | L4 Q/s | L4 VRAM GB | T4 P50 / P95 | T4 Q/s |
|---|---|---|---|---|---|---|---|
| XLM-R base | truncation | 40,5 | 19 / 39 | 45,4 | 0,55 | 19 / 40 | 45,7 |
| XLM-R base | sliding 512/128 | 76,2 | 32 / 101 | 24,3 | 0,67 | 55 / 165 | 13,6 |
| XLM-R base | bm25_top3 | 72,8 | 33 / 86 | 24,8 | 0,57 | 43 / 102 | 19,7 |
| PhoBERT (PyVi) | sliding 256/64 | 76,1 | 56 / 188 | 13,6 | 0,41 | 80 / 243 | 9,9 |
| mmBERT-4096 | windows 512/128 | 72,0 | 50 / 198 | 13,5 | 0,77 | 114 / 376 | 6,8 |
| mmBERT-4096 | full_4096 | 79,5 | 44 / 235 | 10,7 | 0,88 | 115 / 546 | 4,5 |
| mmBERT-4096 | full_8192 | 79,3 | 45 / 341 | 11,7 | 1,60 | 118 / 792 | 4,7 |
| XLM-R Longformer | full_4096 | 72,2 | 117 / 411 | 5,7 | 1,21 | 144 / 530 | 4,4 |
| PhoBERT-Longformer (PyVi) | full_4096 | 72,3 | 101 / 345 | 7,0 | 0,70 | 138 / 458 | 5,3 |
| BigBird (tiếng Anh) | full_4096 | 29,6 | 221 / 670 | 4,0 | 0,96 | 325 / 978 | 2,7 |

Bảng đầy đủ (mọi mô hình x chiến lược x 3 tập, hai GPU cạnh nhau, có thông lượng theo lô và phần PyVi) nằm ở `runs/*speed_*` (đã archive) và dựng bằng `scripts/summarize_speed.py`. Ba điều cần nhớ khi đọc:
(1) độ trễ gồm cả phần CPU, nên T4 (2 CPU) chậm hơn L4 mà không chỉ do GPU: trung vị tỉ lệ T4/L4 theo thời gian trung bình là 1,33 trên VlogQA (khoảng 1,8 đến 2,5 cho encoder dày đọc nhiều cửa sổ, 1,3 đến 1,5 cho Longformer/BigBird, gần 1 cho `truncation`);
(2) phân phối độ trễ lệch phải vì độ dài transcript rất khác nhau, nên P95 gấp 1,6 đến 7,6 lần P50 (trung vị 3 lần, trên L4) và Q/s (theo trung bình) thấp hơn 1000 / P50;
(3) T4 chỉ là đại diện thô của RTX 4060 laptop.

### Hàng đợi và chạy nền

```bash
nohup bash scripts/run_queue.sh \
    configs/train/b_viquad_xlmr_base.yaml \
    configs/train/b_viquad_mbert.yaml \
    "train --config configs/train/d_viquad2_xlmr_base_noans.yaml --set run.seed=123" \
    > /content/work/queue.out 2>&1 &
cat /content/drive/MyDrive/CaoHoc2026/WORKSPACE/runs/btl_nlp/queue_status.txt
```

Mỗi mục là một đường dẫn `configs/...` (chạy `train.py --config`) hoặc `"<script> <tham số>"` (`train`, `evaluate`, `eda`, ...);
`--file queue.txt` đọc thêm mục từ file (mỗi dòng một mục, `#` là chú thích). Chạy tuần tự, **mục nào lỗi thì ghi nhận và chạy tiếp
mục sau**. `queue_status.txt` (trên Drive, mặc định `$EXTQA_RUNS_ROOT/queue_status.txt`) được ghi lại sau mỗi thay đổi:
`PENDING`, `RUNNING`, `DONE`, `FAILED rc=...` kèm thư mục run. Stdout và stderr của từng mục (kể cả traceback) lưu ở
`/content/work/queue_logs/` và được copy vào thư mục run của mục đó thành `stdout_stderr.log` khi mục kết thúc. Mã thoát 0 nếu
mọi mục thành công.

### Tự dọn và tự dừng VM khi hàng đợi xong (không cần `colab` CLI)

Đăng nhập `colab` CLI hết hạn sau khoảng 16 giờ (chính sách phiên của Workspace, không đổi được), nên hàng đợi dài không được
dựa vào `colab stop` ở cuối. Thay vào đó hàng đợi tự dọn **ngay trên VM**:

| Thành phần | Việc làm |
|---|---|
| `scripts/sync_loop.sh` | mỗi 15 phút (đổi bằng `SYNC_INTERVAL`) hai lượt `rclone copy` sang Drive: (1) các file đã xong (`--min-age 2m`), (2) riêng `*.log`, `*.jsonl`, `*.json`, `*.txt` **không** có `--min-age` (`train.log` và `metrics.jsonl` được ghi lại mỗi ~2 phút nên lượt 1 không bao giờ lấy được chúng). Ghi pid vào `/content/work/sync.pid` |
| `scripts/run_queue.sh --finalize` | khi hàng đợi kết thúc **vì bất kỳ lý do nào** (xong, mục lỗi, SIGTERM/SIGINT, abort do `set -u`) chạy `scripts/queue_finalize.sh` từ một `trap EXIT`. SIGKILL là trường hợp duy nhất không bắt được |
| `scripts/queue_finalize.sh` | (a) dừng vòng sync; (b) `rclone copy` lần cuối toàn bộ thư mục runs, **không** có `--min-age`, thử lại tối đa 3 lần; (c) `rclone check --one-way`, ghi `finalize_status.txt` rồi upload nó lên Drive (`runs/btl_nlp/finalize_status_<ngày-giờ UTC>.txt`, tên mới cho mỗi hàng đợi nên không ghi đè bản cũ); (d) xóa `rclone.conf` và token Hugging Face (`shred -u`, không được thì `rm`); (e) ghi file cờ `/content/work/QUEUE_DONE` |
| `scripts/colab_autostop.py` | luồng canh **bên trong kernel Jupyter**: thấy `QUEUE_DONE` thì gọi `google.colab.runtime.unassign()`, không được thì POST thẳng tới `http://$TBE_RUNTIME_ADDR/unassign` (chính là lời gọi mà hàm trên thực hiện trước tiên). Không được cả hai thì chỉ ghi log và để VM idle (Colab sẽ tự thu hồi, lúc đó bí mật đã bị xóa). Log ở `/content/work/autostop.log` |

Lý do luồng canh phải nằm trong kernel: `runtime.unassign()` kết thúc bằng một lời gọi qua kênh frontend của notebook, mà một tiến
trình bash chạy nền không có. Phòng hờ kernel bị khởi động lại, `queue_finalize.sh` cũng tự POST tới runtime manager nếu 5 phút
sau khi ghi `QUEUE_DONE` mà VM vẫn còn sống.

**An toàn.** `--finalize` mặc định TẮT (nó xóa thông tin đăng nhập; chạy nhầm trên máy của bạn sẽ xóa `~/.config/rclone/rclone.conf`).
Nếu bước copy hoặc check cuối **không** xác nhận được kết quả đã lên Drive thì bí mật vẫn bị xóa nhưng VM **không** bị giải phóng
(kết quả chỉ còn trên ổ VM; file `finalize_status_*.txt` ghi `verdict: SYNC_INCOMPLETE`). Ép giải phóng bằng
`FINALIZE_SHUTDOWN_ON_FAILED_SYNC=1`. Gỡ lỗi mà không tắt VM: `--no-shutdown` (hoặc `FINALIZE_NO_SHUTDOWN=1`), khi đó chỉ ghi
`QUEUE_CLEANED`, không ghi `QUEUE_DONE`.

Cách khởi chạy (mỗi khối là một lần `colab exec`; chỉ đưa mục `[gdrive]` của `rclone.conf` lên VM qua stdin, không bao giờ đưa `[gmail]`):

```python
# 1) Cell Python, chạy TRƯỚC: cài luồng canh trong kernel (xóa file cờ cũ nếu còn)
import importlib.util
spec = importlib.util.spec_from_file_location(
    "colab_autostop", "/content/work/btl_nlp/scripts/colab_autostop.py")
autostop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(autostop)
autostop.start()          # luồng daemon; ghi "armed" vào /content/work/autostop.log
```

```bash
%%bash
# 2) Vòng sync + hàng đợi (có finalizer)
cd /content/work/btl_nlp
rm -f /content/work/QUEUE_DONE /content/work/QUEUE_CLEANED /content/work/STOP_SYNC
mkdir -p /content/work/runs /content/work/ckpt /content/logs
export EXTQA_RUNS_ROOT=/content/work/runs EXTQA_LOCAL_CKPT_DIR=/content/work/ckpt EXTQA_DATA_ROOT=/content/work/data
export HF_HUB_DISABLE_PROGRESS_BARS=1
nohup bash scripts/sync_loop.sh > /dev/null 2>&1 &
nohup bash scripts/run_queue.sh --finalize \
    configs/train/b_viquad_xlmr_base.yaml \
    configs/train/vlogqa_xlmr_base.yaml \
    > /content/work/queue.out 2>&1 &
echo $! > /content/work/queue.pid
```

Kiểm tra giữa chừng: `tail /content/work/autostop.log` (phải có dòng `armed ... TBE_RUNTIME_ADDR set`), `tail /content/logs/sync.log`.
Đừng khởi động lại kernel sau khi đã cài luồng canh. Sau khi VM tự biến mất, kiểm tra từ máy của bạn (không cần CLI):
`rclone lsf gdrive:CaoHoc2026/WORKSPACE/runs/btl_nlp | grep finalize_status` rồi `rclone cat` file mới nhất (phải có `verdict: SYNC_OK`), rồi archive sang `gmail:` như thường lệ.

**VM bị thu hồi khi kernel rảnh (đã xảy ra 2026-12-08).** Colab thu hồi VM nếu kernel Jupyter không có hoạt động khoảng 20 phút,
**kể cả khi GPU đang chạy 100% bằng tiến trình `nohup`**: một VM L4 đang train biến mất sau 38 phút vì từ lúc khởi chạy đến lúc gọi
lại lần đầu là 23 phút không có lệnh `colab exec` nào. Vì vậy trong lúc hàng đợi chạy phải có một lệnh `colab exec` rất nhẹ (ví dụ
`tail` của log) **ít nhất mỗi 8-10 phút**, chạy từ vòng lặp nền trên máy của bạn. Luồng canh tự dừng không thay thế việc này (luồng
nền trong kernel không tính là hoạt động). Đăng nhập CLI chỉ cần còn hiệu lực trong suốt thời gian đó (khoảng 16 giờ), không cần ở
lúc hàng đợi kết thúc.

**Tiếp tục train trên VM mới khi VM cũ mất.** `checkpoints/last` (ghi mỗi `save_every_steps`) được vòng sync đẩy lên Drive cùng thư
mục run (`SYNC_INTERVAL=600` cho run dài). Trên VM mới, sau khi chạy `vm_setup.sh` và đưa `[gdrive]` lên:

```bash
R=20261208-xxxxxx-vlogqa_mmbert_long4096          # tên thư mục run đã sync
rclone copy gdrive:CaoHoc2026/WORKSPACE/runs/btl_nlp/$R /content/work/runs/$R --transfers 4
EXTQA_RUNS_ROOT=/content/work/runs EXTQA_LOCAL_CKPT_DIR=/content/work/ckpt EXTQA_DATA_ROOT=/content/work/data \
    python scripts/train.py --resume /content/work/runs/$R
```

(đường dẫn resume được test tự động: `tests/test_checkpoint_staging.py::test_training_with_staging_resumes_from_the_run_copy_on_a_new_vm`).

### Resume khi VM bị thu hồi

Cuối mỗi epoch (và mỗi `save_every_steps` nếu đặt) trainer ghi `checkpoints/last/training_state.pt`
(model, optimizer, scheduler, scaler, bước, RNG), ghi file tạm rồi đổi tên nên không bao giờ hỏng giữa chừng.
Chỉ giữ **một** `last` và **một** `best`. Tiếp tục:

```bash
python scripts/train.py --resume /content/drive/.../runs/btl_nlp/20261207-101500-b_viquad_xlmr_base
```

Run giữ nguyên config ban đầu (nên không cho `--set` khi `--resume`). Log được ghi nối tiếp, `run.json` thêm mục
`resumes` (có `previous_status` và `unclean_stop: true` nếu tiến trình trước bị `kill -9` / mất VM nên chưa kịp ghi trạng thái
kết thúc; khi đó log in cảnh báo). Ctrl-C hoặc SIGTERM được bắt: `run.json` đổi ngay thành `status: interrupted` kèm `end_time`.
Resume một run đã hoàn tất (đã xóa `last`) không huấn luyện lại, chỉ báo "already completed". Test tự động kiểm tra: chạy dừng giữa epoch rồi resume cho ra đúng trọng số như chạy liền.

## 5. Một run trông như thế nào (bằng chứng huấn luyện)

```text
runs/20261207-101500-b_viquad_xlmr_base/
  train.log        timestamp | mức log | epoch, step, loss, lr, grad_norm, samples/s, tokens/s, VRAM, elapsed, ETA
  metrics.jsonl    mỗi dòng một bản ghi JSON hợp lệ (inf/nan, ví dụ grad_norm khi fp16 tràn số, được ghi là null)
  config.yaml      cấu hình đã giải quyết đầy đủ
  run.json         git commit (và dirty), GPU, python/torch/cuda, pip freeze, giờ bắt đầu/kết thúc, resumes
  git_diff.patch   chỉ có khi cây git đang dirty: `git diff HEAD` lúc chạy (file chưa theo dõi nằm ở run.json `git_untracked`)
  stdout_stderr.log  do run_queue.sh copy vào (stdout + stderr của tiến trình, có cả traceback)
  nvidia-smi.txt   trạng thái GPU lúc bắt đầu, resume, kết thúc
  tensorboard/     tensorboard --logdir runs
  checkpoints/last/training_state.pt     để resume (bị xóa khi run thành công, nếu delete_last_checkpoint)
  checkpoints/best/                      bundle fp32 của epoch có dev F1 cao nhất
  export/                                bundle fp16 (safetensors + tokenizer + meta) để mang đi
  train_summary.json, test_metrics.json  kết quả cuối
  export_check.json                      so sánh fp32 best và fp16 export trên cùng tập dev
```

Dòng log mẫu:

```text
2026-12-07 10:21:33 | INFO    | epoch 1/3 | step 100/5340 (1.9%) | loss 2.3412 | lr 1.87e-05 | grad_norm 4.10 | 38.2 samples/s 9812 tok/s | VRAM 6.12/15.0 GB (peak 6.80) | elapsed 00:04:21 | ETA 03:48:02
```

Đánh giá (`scripts/evaluate.py`) tạo run riêng với `results.md` (bảng EM, F1, CI, HasAns/NoAns, coverage, Recall@K,
số chunk, P50/P95, câu hỏi/giây, VRAM), `results.json`, `predictions/*.jsonl`, `errors/*.json`, `tradeoff_*.png`.

## 6. Mang mô hình về laptop

```bash
# trên VM hoặc laptop: export đã có sẵn trong run, hoặc export lại từ best
python scripts/export_model.py --ckpt runs/<run>/checkpoints/best --out export/xlmr_base_viquad

# laptop: không cần dữ liệu, không cần tải trọng số pretrained (kiến trúc nằm trong config.json)
python scripts/infer.py --ckpt export/xlmr_base_viquad --question "Thủ đô của Việt Nam là gì?" \
    --context-file tai_lieu.txt --strategy sliding_window
python scripts/demo.py --ckpt export/xlmr_base_viquad          # Gradio: nhập câu hỏi + văn bản, xem đáp án và đoạn nguồn
```

`--strategy`: `truncation`, `sliding_window`, `bm25_top_k` (kèm `--top-k`), `full` (cửa sổ dài nhất mô hình cho phép).
`--max-length` và `--stride` mặc định theo giá trị lúc train. Model PhoBERT cần `pip install pyvi` trên laptop.
Bundle fp16 của XLM-R base khoảng 0,55 GB, chạy được trên RTX 4060 8 GB và trên CPU (chậm hơn).

## 7. Giải thích hệ thống (để trình bày)

**Mô hình** (`models/span_qa.py`). `H = Encoder(question, context)`; với mỗi token `i`:
`z_start_i = W_s·h_i + b_s`, `z_end_i = W_e·h_i + b_e` (một `Linear(hidden, 2)`).
`loss = [CE(z_start, vị trí đầu) + CE(z_end, vị trí cuối)] / 2`, softmax trên trục chuỗi; token padding bị che.
Nhãn là chỉ số token đầu/cuối của đáp án, hoặc **chỉ số 0 (CLS)** nếu đáp án không nằm trọn trong cửa sổ hoặc câu hỏi
không có đáp án. Đây là cách ViQuAD 2.0 được xử lý: `S_null = z_start[CLS] + z_end[CLS]`.

**Cửa sổ và offset** (`data/window_encoder.py`, `data/features.py`). Tokenizer fast cắt `[CLS] câu hỏi [SEP] ngữ cảnh`
thành các cửa sổ với `stride` = số token ngữ cảnh **chồng lấn** (không phải bước nhảy). Mỗi token giữ offset ký tự trong
ngữ cảnh gốc; câu hỏi và token đặc biệt có offset `(-1, -1)`. Số cửa sổ khớp công thức của đề cương
`N = max(1, ceil((L - W) / (W - O)) + 1)` (có test). Nhãn: ký tự đáp án -> token (`searchsorted` trên offset).

**PhoBERT** (`data/phobert_adapter.py`). Tokenizer của PhoBERT chậm, không có `offset_mapping` và đòi văn bản đã
tách từ. Adapter: tách từ bằng segmenter cắm-được (`pyvi`, `whitespace` hoặc `module:hàm`), khớp từng từ về vị trí ký tự
gốc (`_` trong từ ghép tương ứng khoảng trắng), BPE từng từ, mọi sub-token thừa hưởng span của từ. Hệ quả cần nêu trong
báo cáo: nhãn và đáp án dự đoán **bám theo ranh giới từ**; nếu đáp án vàng bắt đầu giữa một từ ghép (ví dụ "Nam" trong
"Việt_Nam") thì span mở rộng ra cả từ. Nếu đầu ra segmenter không khớp văn bản, ngữ cảnh đó rơi về tách theo khoảng trắng
(đếm ở `fallback_contexts`).

**Giải mã** (`inference/span_decoder.py`). Điểm span `S(i, j) = z_start[i] + z_end[j]`, `i <= j`, độ dài <= 64 token, chỉ
xét token ngữ cảnh; ánh xạ về ký tự gốc, cắt khoảng trắng đầu/cuối; gộp ứng viên trùng span giữa các cửa sổ chồng lấn.
Null score của tài liệu = **min** `S_null` qua các cửa sổ. Trả lời "không có đáp án" nếu `S_null - S_best > τ`;
`τ` được chọn trên dev (quét mọi ngưỡng trong một lượt sắp xếp) và lưu cùng checkpoint.

**Chiến lược văn bản dài** (`inference/pipeline.py`): `truncation` (cửa sổ đầu), `sliding_window` (mọi cửa sổ),
`retrieve` (xếp hạng cửa sổ bằng BM25 hoặc dense, đọc top-K), `oracle` (cửa sổ chứa đáp án vàng, chỉ để chẩn đoán),
`full` (một cửa sổ rất dài cho encoder dài). Mỗi dự đoán lưu: số cửa sổ đã đọc, đáp án vàng có nằm trong các cửa sổ đã đọc
không (**coverage**), thứ hạng của cửa sổ chứa đáp án (**Recall@K**), thời gian từng giai đoạn.

**ViQuAD-Long** (`data/long_context.py`). Giữ nguyên câu hỏi, đáp án và đoạn bằng chứng; thêm đoạn gây nhiễu từ **bài khác**
(`random` hoặc `hard` = BM25 gần chủ đề), loại mọi đoạn chứa chuỗi đáp án, đến 512/1k/2k/4k token; đoạn vàng ở đầu/giữa/cuối.
Cùng bộ câu hỏi ở mọi mức; với mỗi câu hỏi và mỗi độ dài, 3 vị trí dùng **cùng** dãy distractor (chỉ vị trí đoạn vàng đổi);
seed cố định; `answer_start` được dịch và kiểm tra từng ví dụ. Distractor chỉ lấy từ cùng split.
`max_questions` **không** lấy N dòng đầu (file nguồn sắp theo bài, 600 dòng đầu của ViQuAD2 test chỉ có 3 title): nó lấy mẫu
**phân tầng theo title**, có seed, tất định (`sample_allocation: proportional | equal`), tính sau khi đã loại câu không trả lời
được và đoạn vàng quá dài. `manifest_<split>.json` có khối `diagnostics`: số câu hỏi, số title, số context, số câu hỏi trên mỗi
title (min/median/mean/max, từng title); build dừng với lỗi nếu số title < `min_titles` (mặc định 10; `fail_on_few_titles: false`
thì chỉ cảnh báo), vì bootstrap theo title cần nhiều bài.

**Metric** (`evaluation/metrics.py`). Chuẩn hóa: NFC, chữ thường, bỏ dấu câu và ký hiệu, dấu gạch ngang thành khoảng trắng,
**giữ dấu thanh**; F1 theo âm tiết với giao đa tập; lấy điểm cao nhất trên các đáp án vàng; câu không trả lời đúng khi dự đoán
rỗng. Báo cáo EM, F1, HasAns, NoAns và P/R/F1 phân loại no-answer. Bootstrap 95% CI, bootstrap ghép cặp cho chênh lệch F1.

**Phân loại lỗi** (`evaluation/error_analysis.py`): `correct`, `answer_not_read` (mất đáp án do cắt/retrieval/biên cửa sổ),
`wrong_span`, `boundary_too_long/short`, `partial_overlap`, `false_no_answer`, `false_answer`.

## 8. Giới hạn và điểm khác đề cương (nên nêu trong báo cáo)

* **ViNewsQA không có** trong dữ liệu đã chuẩn bị, nên E4 và E5 của đề cương chưa làm được. Thay bằng fine-tune trực tiếp
  VlogQA và test chéo ViQuAD -> XQuAD-vi / MLQA-vi / VlogQA.
* Dữ liệu là **ViQuAD 2.0**; thí nghiệm B lọc câu có đáp án để so sánh với ViQuAD 1.0.
* **Shared Normalization** (giai đoạn 4, tùy chọn) chưa cài: cần batch theo câu hỏi và softmax chung trên nhóm cửa sổ.
  Hiện chỉ có cách đóng góp tương đương ở mức huấn luyện: cửa sổ không chứa đáp án có nhãn CLS và
  `features.negative_keep_prob` để cân bằng.
* PhoBERT: span bám ranh giới từ (xem mục 7); pyvi chậm (vài phút cho vài nghìn ngữ cảnh), ngữ cảnh được cache theo
  từng ngữ cảnh nên các câu hỏi chung ngữ cảnh chỉ tách từ một lần.
* `markussagen/xlm-roberta-longformer-base-4096` (Apache-2.0, 250k từ vựng XLM-R) có `config.json` ghi `model_type: xlm-roberta`
  (nên `AutoModel` sẽ tạo XLM-R attention dày, **không phải** Longformer) và tên trọng số bắt đầu bằng `roberta.`.
  `SpanQAModel.from_pretrained_encoder` tự nhận ra (có `attention_window`), dựng `LongformerModel` thật, bỏ tiền tố `roberta.`
  và `lm_head`, và báo lỗi nếu còn trọng số nào không được nạp (không để khởi tạo ngẫu nhiên âm thầm). Cửa sổ trượt 512 token;
  mô hình được mở rộng lên 4096 vị trí bằng tiền huấn luyện tiếp **chỉ trên WikiText-103 tiếng Anh** (tác giả: nhằm thử có thể
  bỏ qua tiền huấn luyện dài cho ngôn ngữ ít tài nguyên), nên embedding vị trí 512-4096 chưa thấy tiếng Việt.
* **Encoder attention thưa** (Longformer, BigBird; `SpanQAModel.length_multiple`): độ dài đầu vào phải là bội của cửa sổ
  (Longformer, 512 cho XLM-R Longformer) hoặc của `block_size` (BigBird, 64). Hugging Face tự đệm khi thiếu nhưng cảnh báo và sao chép
  batch, nên `QACollator` đệm sẵn (train: bội chung nhỏ nhất của 8 và giá trị đó; pipeline: đúng giá trị đó). Logit được cắt về độ
  dài thật của từng cửa sổ trước khi giải mã, nên offset ký tự và span không đổi (có test: kết quả giống hệt khi đệm thêm).
  Longformer: `model.global_attention_on_question: true` đặt global attention lên `[CLS]` và mọi token trước ngữ cảnh (câu hỏi);
  cấu hình bật cờ này cho encoder không phải Longformer bị từ chối ngay.
* **BigBird** (`google/bigbird-roberta-base`, Apache-2.0, **chỉ tiếng Anh**, 4096 vị trí, `block_sparse`, block 64, 3 block ngẫu nhiên):
  không có BigBird đa ngôn ngữ hay tiếng Việt trên Hub (đã tìm ngày 2026-12-08; chỉ có Hàn, Nhật, Trung, Indonesia nhỏ và DNA), nên đây là
  **mốc tham chiếu**, không phải mô hình công bằng cho tiếng Việt. Bộ tách từ SentencePiece 50k của nó không có nhiều tổ hợp dấu tiếng
  Việt: trên văn bản VlogQA khoảng 15% token là `<unk>` và một từ tốn khoảng 2,7 token (XLM-R: 1,06), nên cửa sổ 4096 token chỉ chứa
  khoảng 1500 từ. Offset ký tự vẫn đúng (token `<unk>` giữ offset của các ký tự nó thay), nhưng mô hình không đọc được phần nội dung đó.
  Hai chỗ khác với Hugging Face mà code đã xử lý (`models/span_qa.py`, `models/bigbird_patch.py`): (1) BigBird chỉ chạy block-sparse với
  đầu vào dài hơn `(5 + 2·num_random_blocks)·block_size` = 704 token, ngắn hơn thì chuyển sang attention dày **và không bao giờ chuyển
  lại** (một cửa sổ ngắn làm mọi cửa sổ 4096 sau đó thành attention dày); ở đây kiểu attention được chọn theo từng lần gọi.
  Các cửa sổ 512 token của baseline cửa sổ trượt vì vậy luôn chạy attention dày. (2) Phiên bản transformers 5.24-5.26 luôn dựng ma trận
  xác suất đầy đủ `n x n` sau mỗi lớp (0,8 GB cho 2 cửa sổ 4096 ở bf16) và lỗi dtype dưới autocast; patch bỏ phần dựng ma trận đó
  (kết quả giống hệt, test so sánh) và chạy lõi attention với một dtype. Khi `eval()` Hugging Face tắt block ngẫu nhiên (xác định),
  khi train bật (hạt giống theo lớp), nên train và eval không hoàn toàn cùng mẫu attention.
* `bluenguyen/longformer-phobert-base-4096` (Longformer tiếng Việt: PhoBERT-base chuyển sang Longformer, cửa sổ 256, 4098 vị trí, tiền
  huấn luyện tiếp 5000 bước MLM trên Binhvq News; thẻ mô hình ít người dùng, không ghi giấy phép) cùng định dạng "Longformer đội lốt"
  (`roberta.*`), dùng bộ chuyển PhoBERT (pyvi) như mục 7. `configs/train/vlogqa_phobert_longformer4096.yaml` là tùy chọn.
* Longformer / mmBERT / BigBird cho đầu vào dài cần `gradient_checkpointing` và batch nhỏ. Cấu hình hyperparameter là điểm xuất phát,
  chưa tinh chỉnh.
* Đo latency chỉ có nghĩa khi cùng phần cứng, `latency_mode: true` (mỗi lần một câu hỏi, có warm-up).

## 9. Kiểm thử

```bash
pytest                      # 307 test, không cần mạng (cần gradio mới chạy test demo)
pytest -m network           # thêm 16 test dùng tokenizer thật (mBERT, XLM-R, mmBERT, PhoBERT, XLM-R Longformer, BigBird, PhoBERT Longformer) và model nhỏ từ Hub
```

Các test chính: round-trip offset cho tokenizer fast và adapter PhoBERT, số cửa sổ khớp công thức, giải mã nhiều cửa sổ
chồng lấn, metric, bootstrap, ViQuAD-Long (offset, độ dài, vị trí, tính tất định), resume cho kết quả giống chạy liền,
và chạy thật các script `eda -> build_viquad_long -> train -> export -> evaluate -> infer` trên dữ liệu tổng hợp.
`tests/test_sparse_encoders.py`: Longformer / BigBird ngẫu nhiên nhỏ (không tải gì): forward, đệm theo cửa sổ/block, logit token thật không đổi khi đệm,
offset và span qua pipeline, global attention, BigBird chọn block-sparse/dense theo độ dài rồi quay lại, patch BigBird, bf16, gradient checkpointing,
export fp16 và nạp lại, và `train.py` + `evaluate.py` chạy thật trên hai mô hình đó.
`tests/test_speed_bench.py`: giao thức đo tốc độ (ngân sách token mỗi lần forward, độ chính xác auto, bộ đếm forward/PyVi, resume, `n/a`, `OOM`, báo cáo hai GPU cạnh nhau) trên mô hình CPU nhỏ.

## 10. Checklist ngày thi (2027-01-04)

1. Mang theo thư mục `export/<model>` (fp16) và các thư mục `runs/<...>` của lần train chính
   (`train.log`, `metrics.jsonl`, `run.json`, `nvidia-smi.txt`, `tensorboard/`).
2. Trên laptop: `python scripts/infer.py ...` và `python scripts/demo.py ...` chạy được khi không có mạng.
3. Chuẩn bị giải thích: sơ đồ ở mục 7, bảng kết quả từ `results.md`, ví dụ lỗi từ `errors/*.json`.
