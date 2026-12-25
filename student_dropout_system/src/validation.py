import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

def validate_dataset(df):
    checks = []
    checks.append(('Có cột Target', 'Target' in df.columns, 'Cần có nhãn mục tiêu.'))
    checks.append(('Đúng 4.424 bản ghi', len(df)==4424, f'Thực tế: {len(df)}'))
    checks.append(('Có 36 đặc trưng', len(df.columns)-1==36, f'Thực tế: {len(df.columns)-1}'))
    checks.append(('Không có giá trị thiếu', int(df.isna().sum().sum())==0, f'Thiếu: {int(df.isna().sum().sum())}'))
    checks.append(('Không có dòng trùng', int(df.duplicated().sum())==0, f'Trùng: {int(df.duplicated().sum())}'))
    if 'Target' in df.columns:
        labels = set(df['Target'].astype(str))
        checks.append(('Đủ 3 lớp mục tiêu', labels=={'Dropout','Enrolled','Graduate'}, str(sorted(labels))))
    else:
        checks.append(('Đủ 3 lớp mục tiêu', False, 'Không có cột Target.'))
    return checks

def validate_model_structure(model, name):
    if name == 'MLP':
        return isinstance(model, Pipeline) and 'scaler' in model.named_steps and isinstance(model.named_steps.get('mlp'), MLPClassifier)
    return isinstance(model, DecisionTreeClassifier)
