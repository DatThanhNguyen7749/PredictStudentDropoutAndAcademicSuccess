# Student Dropout Prediction – Streamlit

Ứng dụng trực quan hóa bài toán phân lớp đa lớp dự đoán ba trạng thái `Dropout`, `Enrolled`, `Graduate` bằng đúng hai thuật toán MLP và Decision Tree.

## Cấu trúc

- `app.py`: giao diện Streamlit gồm Dashboard, khám phá dữ liệu, huấn luyện, đánh giá, dự đoán, giải thích và kiểm định.
- `src/data_loader.py`: đọc CSV/ZIP, tách X/y.
- `src/training.py`: chia dữ liệu, GridSearchCV, huấn luyện và lưu mô hình.
- `src/validation.py`: kiểm tra dữ liệu và cấu trúc pipeline.
- `src/interpretation.py`: diễn giải kết quả.
- `data/`: dataset ZIP và Excel kết quả tham chiếu.
- `reference_main.py`: source thực nghiệm ban đầu được giữ lại để đối chiếu.

## Cài đặt trên Windows

```bash
cd student_dropout_system
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Nếu PowerShell chặn activate, có thể dùng CMD hoặc chạy trực tiếp `.venv\Scripts\python.exe -m pip install -r requirements.txt` và `.venv\Scripts\python.exe -m streamlit run app.py`.

## Thiết kế thực nghiệm được giữ nguyên

- `train_test_split(test_size=0.20, random_state=42, stratify=y)`.
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- `GridSearchCV(scoring='f1_macro', n_jobs=1, refit=True)`.
- MLP: `Pipeline(StandardScaler(), MLPClassifier(...))`; grid gồm hidden layers `(50,)`, `(100,)`, activation `relu`, solver `adam`, alpha `0.0001`, learning rate `0.001`, max_iter 300.
- Decision Tree: criterion `gini/entropy`, max_depth `None/10/20`, min_samples_split `2/10`, min_samples_leaf `1/4`.
- Không sử dụng SMOTE, không chuẩn hóa Decision Tree.
- Testing chỉ được sử dụng sau khi chọn mô hình tốt nhất qua CV.

## Lưu ý khi diễn giải

Bảng Excel được lưu là kết quả tham chiếu của lần chạy gốc. Kết quả huấn luyện mới trên giao diện được hiển thị riêng, không trộn lẫn CV Macro F1 với Testing Macro F1. Ứng dụng không tự khẳng định lần chạy mới phải trùng tuyệt đối kết quả cũ vì phiên bản thư viện, môi trường và hành vi tối ưu có thể ảnh hưởng kết quả.

Dự đoán chỉ phục vụ minh họa học thuật và hỗ trợ tư vấn; không dùng để đưa ra quyết định bất lợi đối với sinh viên.
