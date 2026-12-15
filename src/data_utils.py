"""Các hàm tiện ích dùng chung cho dự án Placement Prediction.

Gom vào một module để notebook ngắn gọn và mọi phần của dự án dùng
đúng cùng một logic xử lý dữ liệu.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Hằng số cấu hình
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "placementdata.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

ID_COL = "StudentID"
TARGET = "PlacementStatus"
POSITIVE_CLASS = "Placed"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Biến số liên tục
CONTINUOUS_COLS = [
    "CGPA",
    "AptitudeTestScore",
    "SoftSkillsRating",
    "SSC_Marks",
    "HSC_Marks",
]
# Biến số rời rạc (đếm số lần): Internships 0–2, hai biến còn lại 0–3
COUNT_COLS = ["Internships", "Projects", "Workshops/Certifications"]
NUMERIC_COLS = CONTINUOUS_COLS + COUNT_COLS
# Biến nhị phân Yes/No
BINARY_COLS = ["ExtracurricularActivities", "PlacementTraining"]

# Biến tạo thêm ở bước feature engineering
ENGINEERED_COLS = ["AcademicAvg", "ExperienceCount"]


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    """Đọc file CSV gốc từ Kaggle."""
    return pd.read_csv(path)


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia train/test theo stratified sampling trên biến mục tiêu.

    Stratify giữ nguyên tỉ lệ Placed/NotPlaced ở cả hai tập, để metric
    trên test set phản ánh đúng phân phối gốc.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Mã hoá Yes/No → 1/0 và biến mục tiêu Placed → 1, NotPlaced → 0.

    Không cần one-hot vì các biến phân loại đều là nhị phân.
    """
    out = df.copy()
    for col in BINARY_COLS:
        out[col] = (out[col] == "Yes").astype(int)
    out[TARGET] = (out[TARGET] == POSITIVE_CLASS).astype(int)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm các biến tạo mới (ENGINEERED_COLS), giữ nguyên biến gốc.

    Mọi biến chỉ tính từ chính dòng đó, không học tham số từ dữ liệu, nên
    áp dụng cho train và test như nhau mà không gây data leakage.

    Lưu ý: AcademicAvg và ExperienceCount là tổ hợp tuyến tính đúng của các
    biến gốc. Mô hình tuyến tính không nên dùng cùng lúc biến tổng hợp và
    toàn bộ biến thành phần (perfect multicollinearity).
    """
    out = df.copy()
    # Trung bình học lực trên thang 100: CGPA (thang 10) quy đổi ×10
    out["AcademicAvg"] = (out["SSC_Marks"] + out["HSC_Marks"] + out["CGPA"] * 10) / 3
    # Tổng kinh nghiệm thực tế: thực tập + dự án + workshop/chứng chỉ
    out["ExperienceCount"] = out[COUNT_COLS].sum(axis=1)
    return out
