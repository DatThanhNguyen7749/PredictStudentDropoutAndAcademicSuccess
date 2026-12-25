# 🎓 Predict Students' Dropout and Academic Success

Ứng dụng học máy trực quan nhằm **phân loại trạng thái học tập của sinh viên** thành ba nhóm `Dropout`, `Enrolled` và `Graduate`, sử dụng hai thuật toán **Multilayer Perceptron (MLP)** và **Decision Tree**.

Dự án được thực hiện trong khuôn khổ bài tập lớn học phần **Machine Learning**. Ngoài source thực nghiệm Python, dự án có giao diện Streamlit để khám phá dữ liệu, huấn luyện mô hình, đánh giá kết quả và thử dự đoán trên dữ liệu đầu vào.

> **Lưu ý về mục đích sử dụng:** Đây là sản phẩm học thuật để học tập và minh họa quy trình học máy. Kết quả dự đoán không phải kết luận chắc chắn về tương lai của một cá nhân và không được sử dụng làm căn cứ duy nhất để đưa ra quyết định bất lợi đối với sinh viên.

---

## 1. Mục tiêu dự án

- Khảo sát bộ dữ liệu `Predict Students' Dropout and Academic Success`.
- Xây dựng bài toán phân lớp đa lớp với ba nhãn mục tiêu: `Dropout`, `Enrolled`, `Graduate`.
- Huấn luyện và so sánh hai mô hình MLP và Decision Tree.
- Sử dụng Stratified K-Fold Cross Validation và GridSearchCV để lựa chọn tham số.
- Đánh giá mô hình bằng Accuracy, Macro Precision, Macro Recall, Macro F1-score, Weighted F1-score, Classification Report và Confusion Matrix.
- Xây dựng giao diện trực quan để người dùng quan sát dữ liệu, huấn luyện, đánh giá và thử nghiệm dự đoán.

## 2. Công nghệ sử dụng

| Công nghệ / thư viện | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| Streamlit | Xây dựng giao diện web tương tác |
| Pandas, NumPy | Đọc, xử lý và phân tích dữ liệu |
| Scikit-learn | Xây dựng, huấn luyện và đánh giá mô hình |
| Matplotlib, Seaborn | Trực quan hóa dữ liệu và kết quả |
| Joblib | Lưu mô hình đã huấn luyện |
| Openpyxl | Đọc bảng kết quả Excel |
| Pytest | Kiểm thử một số chức năng của dự án |

## 3. Bộ dữ liệu

Dự án sử dụng bộ dữ liệu **Predict Students' Dropout and Academic Success** từ UCI Machine Learning Repository.

- Số lượng bản ghi: **4.424 sinh viên**.
- Số thuộc tính đầu vào: **36**.
- Số thuộc tính mục tiêu: **1** (`Target`).
- Tổng số cột: **37**.
- Số giá trị thiếu trong bản dữ liệu sử dụng: **0**.
- Số dòng trùng lặp trong bản dữ liệu sử dụng: **0**.

### Phân bố nhãn mục tiêu

| Nhãn | Số lượng | Tỷ lệ |
|---|---:|---:|
| Dropout | 1.421 | 32,12% |
| Enrolled | 794 | 17,95% |
| Graduate | 2.209 | 49,93% |
| **Tổng cộng** | **4.424** | **100%** |

`Target` có ba giá trị:

- **Dropout:** Sinh viên thuộc nhóm bỏ học trong dữ liệu.
- **Enrolled:** Sinh viên thuộc nhóm vẫn đang theo học trong dữ liệu.
- **Graduate:** Sinh viên thuộc nhóm đã tốt nghiệp trong dữ liệu.

Các thuộc tính bao gồm thông tin tuyển sinh, nhân khẩu học, điều kiện kinh tế - xã hội và kết quả học tập ở học kỳ thứ nhất, thứ hai.

**Lưu ý về thời điểm dự đoán:** Bộ dữ liệu có các thuộc tính được ghi nhận sau khi sinh viên đã trải qua học kỳ thứ nhất và thứ hai. Vì vậy, kết quả của mô hình sử dụng đầy đủ 36 thuộc tính không nên được hiểu là khả năng cảnh báo ngay tại thời điểm nhập học. Nếu phát triển hệ thống cảnh báo sớm, cần xác định thời điểm dự đoán và chỉ giữ những thuộc tính thực sự có sẵn tại thời điểm đó.

## 4. Phương pháp thực nghiệm

### 4.1. Tiền xử lý và chia dữ liệu

- Tách `Target` thành nhãn cần dự đoán; 36 cột còn lại được sử dụng làm đặc trưng đầu vào.
- Kiểm tra cột mục tiêu, kiểu dữ liệu, giá trị thiếu, dòng trùng lặp và số lượng lớp.
- Chia dữ liệu thành Training Set và Testing Set theo tỷ lệ **80:20**.
- Sử dụng `stratify=y` để duy trì tỷ lệ các lớp trong hai tập.
- `random_state=42` để có thể tái lập phép chia dữ liệu.

| Tập dữ liệu | Số bản ghi |
|---|---:|
| Training Set | 3.539 |
| Testing Set | 885 |
| **Tổng cộng** | **4.424** |

### 4.2. Cross Validation và tối ưu tham số

Sử dụng `StratifiedKFold` với 5 folds, `shuffle=True`, `random_state=42`. `GridSearchCV` lựa chọn cấu hình dựa trên **Macro F1-score** (`scoring='f1_macro'`). Tập Testing được giữ riêng để đánh giá sau khi lựa chọn mô hình.

**Multilayer Perceptron (MLP)**

- Sử dụng `Pipeline(StandardScaler(), MLPClassifier(...))`.
- `hidden_layer_sizes`: `(50,)`, `(100,)`.
- `activation`: `relu`.
- `solver`: `adam`.
- `alpha`: `0.0001`.
- `learning_rate_init`: `0.001`.
- `max_iter=300`, `tol=0.001`, `early_stopping=False`, `random_state=42`.

Đặt bước chuẩn hóa bên trong Pipeline giúp bộ chuẩn hóa được fit riêng trong từng fold huấn luyện, hạn chế rò rỉ dữ liệu từ validation fold.

**Decision Tree**

- `criterion`: `gini`, `entropy`.
- `max_depth`: `None`, `10`, `20`.
- `min_samples_split`: `2`, `10`.
- `min_samples_leaf`: `1`, `4`.
- `random_state=42`.

Decision Tree không sử dụng StandardScaler vì cây quyết định không yêu cầu chuẩn hóa đặc trưng theo cách mà MLP thường cần.

**Phương án xử lý mất cân bằng:** Thực nghiệm sử dụng baseline, không áp dụng SMOTE hoặc kỹ thuật tăng mẫu. Vì dữ liệu có tỷ lệ lớp khác nhau, Macro F1 và Recall theo từng lớp được chú ý khi đánh giá.

### 4.3. Chỉ số đánh giá

- **Accuracy:** Tỷ lệ dự đoán đúng trên toàn bộ mẫu.
- **Precision:** Mức độ chính xác của các dự đoán thuộc một lớp.
- **Recall:** Khả năng nhận diện đúng các mẫu thực sự thuộc một lớp.
- **F1-score:** Trung bình điều hòa giữa Precision và Recall.
- **Macro F1-score:** Trung bình F1 của các lớp với trọng số ngang nhau; là chỉ số chính để lựa chọn mô hình.
- **Weighted F1-score:** F1 trung bình có tính đến số lượng mẫu của từng lớp.
- **Confusion Matrix:** Ma trận thể hiện số lượng dự đoán đúng và nhầm lẫn giữa các lớp.

## 5. Kết quả thực nghiệm tham chiếu

Bảng dưới đây là kết quả đã ghi nhận trong file Excel kết quả của lần thực nghiệm gốc, trên tập Testing gồm 885 mẫu. Đây là **kết quả tham chiếu**, không phải cam kết rằng mỗi lần chạy lại trên mọi môi trường sẽ cho kết quả giống hệt.

| Chỉ số | MLP | Decision Tree |
|---|---:|---:|
| Accuracy | **73,67%** | 72,09% |
| Macro Precision | **67,80%** | 66,15% |
| Macro Recall | **66,93%** | 65,57% |
| Macro F1-score | **67,30%** | 65,82% |
| Weighted F1-score | **73,41%** | 71,80% |

### Kết quả F1-score theo từng lớp

| Lớp | MLP | Decision Tree |
|---|---:|---:|
| Dropout | **76,00%** | 69,06% |
| Enrolled | 43,37% | **45,31%** |
| Graduate | 82,55% | **83,09%** |

### Nhận xét

- MLP có kết quả tổng thể cao hơn Decision Tree theo Accuracy, Macro Precision, Macro Recall, Macro F1-score và Weighted F1-score trong lần thực nghiệm tham chiếu.
- MLP có F1-score cao hơn ở lớp Dropout.
- Decision Tree có F1-score nhỉnh hơn ở hai lớp Enrolled và Graduate trong bảng kết quả tham chiếu.
- Cả hai mô hình đều có kết quả ở lớp Enrolled thấp hơn đáng kể so với hai lớp còn lại. Đây là điểm cần được chú ý khi diễn giải và định hướng cải thiện mô hình.

## 6. Giao diện ứng dụng

Ứng dụng Streamlit có các khu vực chức năng:

1. **Dashboard:** Tổng quan dữ liệu, phân bố nhãn và kết quả thực nghiệm tham chiếu.
2. **Khám phá dữ liệu:** Xem dữ liệu mẫu, thống kê, phân bố Target, kiểu dữ liệu và giá trị thiếu.
3. **Huấn luyện mô hình:** Chạy GridSearchCV cho MLP và Decision Tree, hiển thị kết quả Cross Validation và Testing.
4. **Đánh giá mô hình:** So sánh các chỉ số, xem Classification Report và Confusion Matrix.
5. **Dự đoán sinh viên:** Thử dự đoán từ một dòng trong dataset hoặc từ file CSV có đủ 36 đặc trưng.
6. **Giải thích mô hình:** Trình bày nguyên lý MLP, Decision Tree, Loss Curve và Feature Importance.
7. **Kiểm định hệ thống:** Kiểm tra cấu trúc dữ liệu và cấu trúc pipeline mô hình.

## 7. Cấu trúc thư mục

```text
student_dropout_system/
├── app.py                         # Ứng dụng Streamlit
├── reference_main.py              # Source thực nghiệm Python ban đầu
├── requirements.txt               # Danh sách thư viện
├── README.md                      # Tài liệu dự án
├── data/
│   ├── predict+students+dropout+and+academic+success.zip
│   └── chapter3_results_reference.xlsx
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Đọc dữ liệu CSV/ZIP
│   ├── training.py                 # Chia dữ liệu, CV, GridSearchCV, huấn luyện
│   ├── validation.py               # Kiểm tra dữ liệu và cấu trúc mô hình
│   └── interpretation.py           # Nội dung diễn giải dự đoán
├── tests/
│   ├── conftest.py
│   └── test_validation.py          # Kiểm thử các hàm kiểm định
└── outputs/                        # Được tạo sau khi huấn luyện
```

## 8. Cài đặt và chạy trên Windows

### Bước 1. Tải source code

Clone repository về máy hoặc tải ZIP từ GitHub và giải nén. Mở CMD tại thư mục `student_dropout_system` — thư mục chứa `app.py` và `requirements.txt`.

### Bước 2. Tạo môi trường ảo

```bash
python -m venv .venv
```

### Bước 3. Kích hoạt môi trường ảo

Với CMD:

```cmd
.venv\Scripts\activate
```

Nếu sử dụng PowerShell và gặp lỗi Execution Policy, có thể mở CMD thay thế. Không cần kích hoạt môi trường ảo nếu sử dụng trực tiếp đường dẫn Python trong `.venv`.

### Bước 4. Cài đặt thư viện

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Bước 5. Khởi chạy ứng dụng

```bash
streamlit run app.py
```

Streamlit sẽ hiển thị địa chỉ ứng dụng trong cửa sổ terminal và thường tự mở trình duyệt.

### Nếu CMD báo không tìm thấy `requirements.txt`

Hãy kiểm tra thư mục hiện tại:

```cmd
cd
 dir
```

Bạn phải đang ở thư mục dự án đã giải nén, không phải `C:\`, cũng không phải đang đứng bên trong file ZIP. Ví dụ:

```cmd
cd /d "C:\Users\ADMIN\Desktop\MachineLearning\PredictStudentDropout\student_dropout_system"
```

Sau đó chạy lại lệnh cài đặt thư viện.

## 9. Huấn luyện và sử dụng mô hình

1. Khởi chạy ứng dụng bằng `streamlit run app.py`.
2. Mở mục **Kiểm định hệ thống** để kiểm tra cấu trúc dataset.
3. Mở mục **Huấn luyện mô hình**.
4. Nhấn **Bắt đầu huấn luyện cả hai mô hình** và chờ GridSearchCV hoàn thành. Quá trình có thể mất vài phút tùy cấu hình máy.
5. Xem điểm Cross Validation và các chỉ số trên tập Testing.
6. Mở **Đánh giá mô hình** để xem Classification Report và Confusion Matrix.
7. Mở **Dự đoán sinh viên** để thử dự đoán sau khi mô hình đã được huấn luyện trong phiên ứng dụng hiện tại.

Sau khi huấn luyện, các mô hình và metadata được lưu trong thư mục `outputs/`, bao gồm các file mô hình `.joblib` và `model_metadata.json`.

**Lưu ý:** Ứng dụng cần thực hiện huấn luyện trong phiên chạy hiện tại trước khi sử dụng chức năng dự đoán. Bảng kết quả tham chiếu trên Dashboard được đọc từ Excel và độc lập với kết quả của lần huấn luyện mới.

## 10. Kiểm thử

Tại thư mục gốc của dự án, chạy:

```bash
python -m pytest -q
```

Lệnh này chạy các kiểm thử hiện có trong thư mục `tests/`.

## 11. Giới hạn và hướng phát triển

- Dữ liệu có phân bố lớp không đồng đều; hiệu quả ở lớp Enrolled còn hạn chế.
- Mô hình sử dụng các thuộc tính từ cả học kỳ thứ nhất và thứ hai, nên chưa thể mặc định là mô hình cảnh báo sớm tại thời điểm nhập học.
- Kết quả trên một bộ dữ liệu không đảm bảo khả năng khái quát sang trường đại học hoặc nhóm sinh viên khác.
- Feature Importance thể hiện mức độ mô hình sử dụng thuộc tính, không chứng minh quan hệ nhân quả.
- Cần đánh giá thêm tính công bằng, độ ổn định, dữ liệu thay đổi theo thời gian (data drift) và hiệu năng trên dữ liệu độc lập trước khi cân nhắc ứng dụng thực tế.

Các hướng phát triển có thể gồm: xác định rõ mốc thời gian cảnh báo, xây dựng tập đặc trưng chỉ gồm dữ liệu sẵn có tại mốc đó, cải thiện khả năng nhận diện lớp Enrolled, bổ sung giải thích dự đoán và kiểm định mô hình trên dữ liệu từ cơ sở đào tạo khác.

## 12. Tài liệu tham khảo

1. Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. Dataset page: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
2. Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M. T., & Realinho, V. (2021). *Early prediction of student's performance in higher education: a case study*. Trends and Applications in Information Systems and Technologies. https://doi.org/10.1007/978-3-030-72657-7_16
3. Villar, A., & de Andrade, C. R. V. (2024). *Supervised machine learning algorithms for predicting student dropout and academic success: a comparative study*. Discover Artificial Intelligence, 4, 2. https://doi.org/10.1007/s44163-023-00079-z

Bài báo của Villar và de Andrade được sử dụng làm tài liệu tham khảo cho bối cảnh nghiên cứu; thực nghiệm trong repository này vẫn giới hạn ở MLP và Decision Tree, sử dụng phương án baseline không SMOTE như mô tả ở trên.

## 13. Giấy phép và ghi công dữ liệu

Bộ dữ liệu UCI được cung cấp theo giấy phép **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Khi sử dụng hoặc phân phối lại dữ liệu, hãy ghi công các tác giả và tuân thủ điều kiện giấy phép tại trang UCI.

---

**Project:** Predict Students' Dropout and Academic Success  
**Task:** Multi-class classification  
**Models:** Multilayer Perceptron (MLP), Decision Tree  
**Interface:** Streamlit
