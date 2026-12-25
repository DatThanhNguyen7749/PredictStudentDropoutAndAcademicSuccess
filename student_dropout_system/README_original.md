# Thuc nghiem du doan Dropout va Academic Success

## 1. Cau truc
- `main.py`: chuong trinh thuc nghiem tu doc du lieu den huan luyen, toi uu, danh gia va ve bieu do.
- `requirements.txt`: cac thu vien can cai dat.
- `data.csv` hoac file ZIP du lieu: dat cung thu muc voi `main.py`, hoac truyen duong dan bang `--data`.

## 2. Cai dat
Mo CMD/Terminal tai thu muc project:

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Cai thu vien:
```bash
python -m pip install -r requirements.txt
```

## 3. Chay chuong trinh
Neu co `data.csv`:
```bash
python main.py --data data.csv
```

Neu dung file ZIP bo du lieu goc:
```bash
python main.py --data "predict+students+dropout+and+academic+success.zip"
```

Neu muon doi thu muc ket qua:
```bash
python main.py --data data.csv --output outputs
```

## 4. Ket qua
Chuong trinh tao thu muc `outputs/`, gom:
- `chapter3_results.xlsx`: cac bang 3.1 den 3.6 va bao cao phan loai.
- Cac file CSV cho tung bang va ket qua GridSearchCV.
- Bieu do phan bo Target, Confusion Matrix, so sanh chi so, loss curve MLP.
- Bieu do cay quyet dinh va do quan trong dac trung.
- Hai mo hinh da huan luyen (`.joblib`).
- `experiment_summary.json`: tong hop tham so va chi so.

## 5. Luu y hoc thuat
- Chuong trinh dung `;` lam dau phan tach CSV, dung voi bo du lieu goc.
- Chia train/test theo 80:20, stratify, random_state=42.
- StandardScaler duoc dat ben trong Pipeline cua MLP. Vi vay scaler chi duoc fit tren tung tap training cua Cross Validation, tranh data leakage.
- Decision Tree dung du lieu chua chuan hoa.
- GridSearchCV toi uu theo Macro F1-score voi StratifiedKFold 5 folds.
- Tap Testing chi duoc dung mot lan de danh gia cuoi cung.
- Khong ap dung SMOTE vi muc 3.2-3.5 cua bao cao hien tai chua xac dinh su dung SMOTE.

## 6. Luu y khi dien bao cao
Chi dien so lieu vao cac bang sau khi chay code thanh cong. Khong lay diem CV lam diem Test.
Macro Precision, Macro Recall va Macro F1-score la trung binh khong trong so giua ba lop.
Weighted F1-score la F1 trung binh co trong so theo so mau cua tung lop.
