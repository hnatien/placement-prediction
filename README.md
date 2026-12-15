# Placement Prediction

Dự đoán sinh viên có được tuyển dụng (**Placed / NotPlaced**) dựa trên kết quả học tập, kỹ năng và kinh nghiệm.

- **Dataset:** [Placement Prediction Dataset — Kaggle](https://www.kaggle.com/datasets/ruchikakumbhar/placement-prediction-dataset) (10.000 dòng, 12 cột)
- **Giấy phép:** CC0: Public Domain

## Cấu trúc thư mục

```
data/
  raw/placementdata.csv                   # dữ liệu gốc từ Kaggle
  processed/
    train_raw.csv, test_raw.csv           # split 80/20 stratified, chưa xử lý
    train_processed.csv, test_processed.csv  # bỏ ID, mã hoá Yes/No → 1/0, thêm 2 biến mới (feature engineering)
docs/coursework_brief.md                   # tóm tắt yêu cầu đồ án CMP6202
figures/                                   # biểu đồ (PNG): 01–07 EDA, 08 confusion matrix, 09 trọng số mô hình
notebooks/placement_prediction.ipynb       # notebook chính: EDA (mục 1–14), modelling (15–20), đánh giá (21–23)
src/data_utils.py                          # hàm dùng chung: load, split, kiểm tra, mã hoá, tạo biến mới
```

## Kết quả chính

- Mô hình cuối: **Logistic Regression** (C = 0,1, 10 biến gốc), chọn bằng cross-validation 5 lần và `GridSearchCV` trên train set.
- Trên test set: **F1 = 0,773** (lớp Placed), **accuracy = 0,808**.
- Yếu tố quan trọng nhất: điểm năng khiếu (`AptitudeTestScore`), sau đó là placement training và hoạt động ngoại khoá.

## Cài đặt & chạy lại

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/placement_prediction.ipynb
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/placement_prediction.ipynb
```

Hoặc mở `notebooks/placement_prediction.ipynb` bằng Jupyter / VS Code, chọn kernel `.venv`, rồi chạy **Run All**.

Google Colab: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hnatien/placement-prediction/blob/main/notebooks/placement_prediction.ipynb), rồi chọn **Runtime → Run all**. Ô đầu tiên của mục 3 tự tải repo về, không cần cài thêm gì.
Mọi bước ngẫu nhiên dùng `random_state=42`, nên chạy lại sẽ cho cùng một kết quả.
