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
figures/                                   # biểu đồ EDA (PNG): 01–07
notebooks/placement_prediction.ipynb       # notebook chính: EDA (mục 1–14)
src/data_utils.py                          # hàm dùng chung: load, split, kiểm tra, mã hoá, tạo biến mới
```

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
Mọi bước ngẫu nhiên dùng `random_state=42`, nên chạy lại sẽ cho cùng một kết quả.
