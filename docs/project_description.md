# Mô tả dự án: Retail Churn MLOps

## 1. Tổng quan

**Retail Churn MLOps** dự đoán khả năng một khách hàng bán lẻ ngừng mua hàng (churn), và đưa model đó vào một quy trình MLOps hoàn chỉnh:

```
Raw data → Feature + nhãn churn → Train (MLflow tracking) → FastAPI → Docker → GitHub Actions CI
```

Dự án nối tiếp Project 6.2 (Customer Segmentation bằng K-Means). Phần "Hướng phát triển" của P6.2 có ghi: *"Churn Prediction: Supervised learning cho at-risk customers"*. Dự án này hiện thực hướng đó, và trọng tâm là **đưa model vào production**, không phải tối ưu độ chính xác.

## 2. Bài toán business

- Chi phí giữ một khách cũ thấp hơn nhiều so với chi phí tìm một khách mới.
- Câu hỏi đặt ra: **"Trong số khách đang mua hàng, ai có nguy cơ không quay lại trong 90 ngày tới?"**
- Đầu ra: xác suất churn cho từng khách. Đội marketing dùng con số này để chọn nhóm cần chăm sóc, ví dụ gửi voucher hoặc email nhắc.

## 3. Dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | UCI Online Retail (giống P6.2) |
| File | `data/raw/online_retail.csv` (~48MB, **không commit lên git**) |
| Thời gian | 01/12/2010 – 09/12/2011 |
| Cột | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country |

**Làm sạch** (`load_clean`):
- Bỏ dòng thiếu `CustomerID`
- Chỉ giữ `Country == "United Kingdom"`
- Giữ `UnitPrice > 0`
- Tạo thêm cột `TotalPrice = Quantity * UnitPrice`. Dòng hủy có `Quantity < 0` nên `TotalPrice` âm.

### Xử lý đơn hủy: khác với P6.2

P6.2 chỉ bỏ các dòng hủy (`InvoiceNo` bắt đầu bằng `C`). Cách đó **chưa đủ**, vì đơn hủy mang một InvoiceNo khác với đơn gốc. Bỏ dòng hủy đi thì đơn gốc vẫn được tính như một đơn mua thật.

| Khách | Đơn gốc | Hủy | Nếu chỉ bỏ dòng `C` |
|---|---|---|---|
| 12346 | `541431`: 74.215 sp, £77k | `C541433`: hủy toàn bộ, 16 phút sau | Bị tính là khách chi £77k, trong khi thực tế không mua gì |
| 15749 | `540815` + `540818` (tháng 1) | `C550456` (tháng 4): hủy gộp cả 2 đơn | Bị tính £44,5k, thực tế chỉ khoảng £21,5k |

Dữ liệu UK có **7.533 dòng hủy, tổng khoảng £540k**. Thử ghép từng dòng hủy với dòng mua gốc (cùng khách, cùng sản phẩm, đúng số lượng) thì chỉ ghép được khoảng £370k, vì khách hay hủy gộp nhiều đơn hoặc hủy theo giá khác. Do đó không thể ghép từng cặp một cách tin cậy.

**Cách xử lý: tính tiền ròng.** Giữ dòng hủy với `TotalPrice` âm, để tiền mua và tiền hủy tự triệt tiêu nhau:
- `Sum_TotalPrice`: tính trên **mọi dòng** trước cutoff, gồm cả dòng hủy.
- `Recency`, `Count_Invoice`, `Count_Stock`: chỉ tính trên các dòng mua (`Quantity > 0`).
- Bỏ khách có `Sum_TotalPrice <= 0`, tức khách chưa thực sự mua gì (ví dụ 12346).
- Khi tạo nhãn, chỉ dòng mua trong cửa sổ nhãn mới được tính là "quay lại".

Dòng hủy xảy ra sau cutoff tự nằm ngoài phần dữ liệu dùng để tính feature, nên cách này **không gây leakage**.

## 4. Định nghĩa nhãn churn

Dataset không có sẵn nhãn churn nên phải tự tạo bằng cách chia theo thời gian:

```
|<----------- Observation window ----------->|<--- Label window (90 ngày) --->|
01/12/2010                               cutoff = 10/09/2011              09/12/2011
         tính FEATURE ở đây                       chỉ dùng để tạo NHÃN
```

- **Tập khách:** khách có ít nhất 1 giao dịch trước `cutoff`.
- **`churn = 1`:** khách **không có giao dịch nào** trong khoảng `[cutoff, cutoff + 90 ngày)`.
- **`churn = 0`:** khách có ít nhất 1 giao dịch trong khoảng đó.

### ⚠️ Data leakage

Feature **chỉ được tính từ giao dịch trước `cutoff`**. Chỉ cần một giao dịch sau cutoff lọt vào phần tính feature là model "nhìn thấy tương lai": điểm số trên tập test sẽ đẹp nhưng không dùng được trong thực tế.

`Recency` được tính là số ngày từ giao dịch gần nhất **đến cutoff**, không tính đến ngày cuối của dataset.

## 5. Features

Phiên bản đầu dùng 5 feature, lấy từ nhóm RFM và bộ 16 feature của P6.2:

| Feature | Ý nghĩa |
|---|---|
| `Recency` | Số ngày từ lần mua gần nhất đến cutoff |
| `Count_Invoice` | Số hóa đơn (Frequency) |
| `Sum_TotalPrice` | Tổng chi tiêu (Monetary) |
| `Count_Stock` | Số sản phẩm khác nhau đã mua |
| `Mean_TotalPriceSumPerInvoice` | Giá trị trung bình mỗi hóa đơn |

Chỉ thêm feature khi đã có một baseline chạy được và có số liệu để so sánh trước/sau.

## 6. Model và đánh giá

| Mục | Lựa chọn |
|---|---|
| Baseline | `Pipeline(StandardScaler, LogisticRegression(class_weight="balanced"))` |
| So sánh | `RandomForestClassifier` |
| Chia dữ liệu | `train_test_split(test_size=0.2, stratify=y, random_state=42)` |
| Metric chính | **ROC-AUC**: không phụ thuộc ngưỡng, ổn khi các lớp lệch nhau |
| Metric phụ | F1, Precision, Recall của lớp churn |

Cần ghi lại **tỷ lệ churn thực tế** của dataset. Đây là mốc để biết model có tốt hơn đoán bừa hay không.

## 7. Theo dõi thí nghiệm bằng MLflow

Mỗi lần chạy `train.py` sẽ tạo một run trong MLflow:
- **params:** tên model, hyperparameter, cutoff, horizon_days
- **metrics:** roc_auc, f1, precision, recall, churn_rate
- **artifact:** model sklearn

Model tốt nhất (theo ROC-AUC) được lưu ra `models/model.joblib` để API dùng.

## 8. API (FastAPI)

| Endpoint | Mô tả |
|---|---|
| `GET /health` | `{"status": "healthy", "model_loaded": true}` |
| `POST /predict` | Nhận feature của 1 khách, trả về xác suất churn |

**Request:**
```json
{
  "Recency": 45,
  "Count_Invoice": 3,
  "Sum_TotalPrice": 520.5,
  "Count_Stock": 27,
  "Mean_TotalPriceSumPerInvoice": 173.5
}
```

**Response:**
```json
{ "churn_probability": 0.72, "churn": true }
```

- Validate input bằng Pydantic: thiếu trường hoặc giá trị âm thì trả về `422`.
- Model được load một lần khi app khởi động (`lifespan`), không load lại ở mỗi request.

## 9. Cấu trúc repo

```
retail-churn-mlops/
├── app/
│   ├── __init__.py
│   └── main.py              # FastAPI
├── data/raw/                # gitignored
├── docs/
│   └── project_description.md
├── models/model.joblib      # model đã train (vài KB, được commit để CI và Docker dùng)
├── tests/
│   └── test_api.py          # pytest, không cần file CSV
├── train.py                 # clean → features → label → train → MLflow
├── Dockerfile
├── requirements.txt
├── .github/workflows/ci.yml
├── .gitignore
└── README.md
```

## 10. Các bước thực hiện

| # | Bước | Hoàn thành khi |
|---|---|---|
| 1 | `train.py` | In ra ROC-AUC và churn rate, MLflow UI so được 2 run (LogReg và RF) |
| 2 | `app/main.py` | Gọi `/predict` trên `/docs` nhận được xác suất churn |
| 3 | `tests/` | `pytest` xanh: health, predict hợp lệ, input sai trả về 422 |
| 4 | `Dockerfile` | `docker build` + `docker run -p 8000:8000`, gọi được `/predict` |
| 5 | GitHub Actions | Push lên GitHub, CI chạy pytest và build Docker image, kết quả xanh |
| 6 | `README.md` | Có sơ đồ kiến trúc, kết quả, cách chạy, ảnh chụp MLflow |

**Môi trường:** Python 3.11 (venv), khớp với image `python:3.11-slim`.

## 11. Ngoài phạm vi

Những phần sau không làm, trừ khi JD yêu cầu: DVC, Feast, Jenkins, Kubernetes, deploy lên cloud, monitoring (Prometheus/Grafana), tối ưu cutoff/horizon.

## 12. Câu hỏi phỏng vấn cần trả lời được

1. Nhãn churn được định nghĩa thế nào, và tại sao chọn 90 ngày?
2. Leakage có thể xảy ra ở đâu, và đã tránh bằng cách nào?
3. Tại sao dùng ROC-AUC mà không dùng accuracy?
4. Model được load lúc nào trong FastAPI, và tại sao?
5. CI kiểm tra những gì? Nếu test fail thì chuyện gì xảy ra?
6. MLflow giúp gì so với ghi kết quả ra file Excel?
