from pathlib import Path
import io, zipfile
import pandas as pd

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
TARGET = "Target"

def load_dataset(uploaded_file=None, path=None):
    if uploaded_file is not None:
        name = getattr(uploaded_file, "name", "uploaded.csv").lower()
        raw = uploaded_file.getvalue()
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                candidates = [n for n in z.namelist() if n.lower().endswith('.csv')]
                if not candidates:
                    raise ValueError("ZIP không chứa CSV.")
                chosen = next((n for n in candidates if Path(n).name.lower() == 'data.csv'), candidates[0])
                df = pd.read_csv(io.BytesIO(z.read(chosen)), sep=';', encoding='utf-8-sig')
        else:
            df = pd.read_csv(io.BytesIO(raw), sep=';', encoding='utf-8-sig')
    else:
        p = Path(path) if path else Path(__file__).resolve().parents[1] / 'data' / 'predict+students+dropout+and+academic+success.zip'
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy dữ liệu: {p}")
        if p.suffix.lower() == '.zip':
            with zipfile.ZipFile(p) as z:
                candidates = [n for n in z.namelist() if n.lower().endswith('.csv')]
                if not candidates:
                    raise ValueError('ZIP không chứa CSV.')
                chosen = next((n for n in candidates if Path(n).name.lower() == 'data.csv'), candidates[0])
                df = pd.read_csv(io.BytesIO(z.read(chosen)), sep=';', encoding='utf-8-sig')
        else:
            df = pd.read_csv(p, sep=';', encoding='utf-8-sig')
    df.columns = [str(c).strip() for c in df.columns]
    if TARGET not in df.columns:
        raise ValueError(f"Thiếu cột {TARGET}.")
    return df

def split_features_target(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(str)
    if not all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes):
        raise TypeError('Tất cả thuộc tính đầu vào phải ở dạng số như source thực nghiệm gốc.')
    return X, y
