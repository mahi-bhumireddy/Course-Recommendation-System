import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.recommender import CourseRecommender


def find_dataset():
    candidates = [
        Path("data/online_course_recommendation_v2.xlsx"),
        Path("data/online_course_recommendation_v2 (1).xlsx"),
        Path("online_course_recommendation_v2.xlsx"),
        Path("online_course_recommendation_v2 (1).xlsx"),
    ]
    for path in candidates:
        if path.exists():
            return path
    # Fallback: grab any .xlsx file inside data/
    xlsx_files = list(Path("data").glob("*.xlsx")) if Path("data").exists() else []
    if xlsx_files:
        return xlsx_files[0]
    raise FileNotFoundError(
        "Could not find the dataset Excel file. Place it inside the 'data/' folder and retry."
    )


def train_and_save(out_path="models/recommender_model.joblib"):
    data_path = find_dataset()
    print(f"Loading dataset from: {data_path}")
    df = pd.read_excel(data_path)

    # Encode categorical features if not already present
    if 'difficulty_num' not in df.columns and 'difficulty_level' in df.columns:
        diff_map = {'Beginner': 1, 'Intermediate': 2, 'Advanced': 3}
        df['difficulty_num'] = df['difficulty_level'].map(diff_map).fillna(1)
    if 'cert_num' not in df.columns and 'certification_offered' in df.columns:
        df['cert_num'] = (df['certification_offered'] == 'Yes').astype(int)
    if 'material_num' not in df.columns and 'study_material_available' in df.columns:
        df['material_num'] = (df['study_material_available'] == 'Yes').astype(int)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    user_item_train = train_df.pivot_table(
        index='user_id', columns='course_name', values='rating', fill_value=0
    )

    rec = CourseRecommender(df=df, user_item_train=user_item_train, train_df=train_df, test_df=test_df)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(rec, out_path)
    print(f"Model saved successfully to {out_path}")


if __name__ == "__main__":
    train_and_save()