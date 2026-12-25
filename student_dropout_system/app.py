from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import load_dataset, split_features_target, CLASS_ORDER
from src.training import train_models
from src.validation import validate_dataset, validate_model_structure
from src.interpretation import CLASS_INFO, explain_prediction

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Student Dropout Prediction',page_icon='🎓',layout='wide')
st.title('🎓 Predict Students Dropout and Academic Success')
st.caption('Ứng dụng minh họa học máy với MLP và Decision Tree | Kết quả chỉ mang tính tham khảo, không dùng để ra quyết định bất lợi đối với sinh viên.')

@st.cache_data
def get_data():
    return load_dataset(path=ROOT/'data'/'predict+students+dropout+and+academic+success.zip')

try:
    df=get_data()
except Exception as e:
    st.error(f'Không thể đọc dataset mặc định: {e}')
    uploaded=st.file_uploader('Tải CSV hoặc ZIP dữ liệu',type=['csv','zip'])
    if uploaded:
        df=load_dataset(uploaded_file=uploaded)
    else:
        st.stop()

if 'df' not in st.session_state: st.session_state.df=df
if 'training' not in st.session_state: st.session_state.training=None

df=st.session_state.df
X,y=split_features_target(df)
with st.sidebar:
    st.header('Điều hướng')
    page=st.radio('Chọn chức năng',['Dashboard','Khám phá dữ liệu','Huấn luyện mô hình','Đánh giá mô hình','Dự đoán sinh viên','Giải thích mô hình','Kiểm định hệ thống'])
    st.divider()
    st.metric('Số bản ghi',f'{len(df):,}')
    st.metric('Số thuộc tính',X.shape[1])
    st.metric('Số lớp',y.nunique())
    upload=st.file_uploader('Thay dataset (CSV/ZIP)',type=['csv','zip'],key='dataset_upload')
    if upload:
        try:
            st.session_state.df=load_dataset(upload_file=upload)
            st.session_state.training=None
            st.success('Đã nạp dữ liệu mới. Hãy kiểm tra trước khi huấn luyện.')
            st.rerun()
        except Exception as e: st.error(str(e))

if page=='Dashboard':
    st.header('Tổng quan hệ thống')
    a,b,c,d=st.columns(4)
    a.metric('Tổng sinh viên',f'{len(df):,}')
    b.metric('Đặc trưng đầu vào',X.shape[1])
    c.metric('Số lớp',y.nunique())
    d.metric('Giá trị thiếu',int(df.isna().sum().sum()))
    left,right=st.columns([1,1])
    with left:
        st.subheader('Phân bố trạng thái học tập')
        counts=y.value_counts().reindex(CLASS_ORDER)
        fig,ax=plt.subplots(); ax.bar(counts.index,counts.values); ax.set_ylabel('Số lượng'); ax.set_xlabel('Target'); ax.tick_params(axis='x',rotation=15); st.pyplot(fig); plt.close(fig)
    with right:
        st.subheader('Mục tiêu nghiên cứu')
        st.markdown('- Phân loại đa lớp: **Dropout, Enrolled, Graduate**.\n- So sánh **MLP** và **Decision Tree**.\n- Baseline, không sử dụng SMOTE.\n- Macro F1 là chỉ số chính.\n- Chỉ sử dụng kết quả như thông tin tham khảo để hỗ trợ tư vấn.')
    st.info('Quy trình: dữ liệu → kiểm tra → chia Train/Test phân tầng 80:20 → GridSearchCV 5 folds → đánh giá tập Test độc lập → dự đoán.')
    st.subheader('Tham chiếu kết quả thực nghiệm đã có trong báo cáo')
    try:
        ref=pd.read_excel(ROOT/'data'/'chapter3_results_reference.xlsx',sheet_name='Bang_3_6_So_sanh')
        st.dataframe(ref,use_container_width=True,hide_index=True)
        st.caption('Đây là kết quả tham chiếu đã ghi nhận trong Excel; không phải kết quả của lần huấn luyện mới trong ứng dụng.')
    except Exception: st.caption('Không tìm thấy bảng kết quả tham chiếu.')

elif page=='Khám phá dữ liệu':
    st.header('Khám phá dữ liệu')
    st.subheader('Xem trước dữ liệu'); st.dataframe(df.head(20),use_container_width=True)
    a,b,c=st.columns(3); a.metric('Dòng',len(df)); b.metric('Cột',len(df.columns)); c.metric('Dòng trùng',int(df.duplicated().sum()))
    st.subheader('Phân bố Target')
    dist=y.value_counts().reindex(CLASS_ORDER).rename('Số lượng').to_frame(); dist['Tỷ lệ (%)']=dist['Số lượng']/len(y)*100
    st.dataframe(dist.style.format({'Tỷ lệ (%)':'{:.2f}%'}),use_container_width=True)
    fig,ax=plt.subplots(); ax.hist([y.map({v:i for i,v in enumerate(CLASS_ORDER)})],bins=np.arange(-.5,3.5,1)); ax.set_xticks(range(3),CLASS_ORDER); ax.set_ylabel('Số lượng'); st.pyplot(fig); plt.close(fig)
    st.subheader('Kiểu dữ liệu và thống kê'); st.dataframe(df.describe().T,use_container_width=True)
    st.subheader('Tỷ lệ giá trị thiếu theo cột'); miss=df.isna().sum().sort_values(ascending=False); st.dataframe(miss[miss>0].rename('Missing').to_frame() if miss.sum() else pd.DataFrame({'Missing':[0]},index=['Toàn bộ dữ liệu']),use_container_width=True)

elif page=='Huấn luyện mô hình':
    st.header('Huấn luyện và tối ưu mô hình')
    st.warning('Quá trình GridSearchCV có thể mất vài phút. Cấu hình được giữ theo source thực nghiệm gốc.')
    with st.expander('Cấu hình thực nghiệm',expanded=True):
        st.write({'Train/Test':'80:20','random_state':42,'StratifiedKFold':5,'scoring':'f1_macro','MLP hidden_layer_sizes':[(50,),(100,)],'MLP activation':'relu','MLP solver':'adam','Decision Tree criterion':['gini','entropy'],'max_depth':[None,10,20],'min_samples_split':[2,10],'min_samples_leaf':[1,4]})
    if st.button('Bắt đầu huấn luyện cả hai mô hình',type='primary'):
        status=st.empty(); bar=st.progress(0)
        try:
            result=train_models(df,output_dir=ROOT/'outputs',progress=lambda msg:status.info(msg))
            st.session_state.training=result
            bar.progress(100); status.success('Huấn luyện hoàn tất.')
        except Exception as e: st.exception(e)
    result=st.session_state.training
    if result:
        st.subheader('Kết quả Cross Validation')
        cv=pd.DataFrame([{'Model':n,'Best CV Macro F1':v['search'].best_score_,'Best parameters':str(v['search'].best_params_)} for n,v in result['artifacts'].items()])
        st.dataframe(cv,use_container_width=True,hide_index=True)
        st.subheader('Kết quả trên tập Testing'); st.dataframe(pd.DataFrame([{'Model':n,**v['metrics']} for n,v in result['artifacts'].items()]).set_index('Model').style.format('{:.4f}'),use_container_width=True)
        st.success('Mô hình đã được lưu trong thư mục outputs/.')

elif page=='Đánh giá mô hình':
    st.header('Đánh giá và so sánh')
    result=st.session_state.training
    if not result:
        st.info('Chưa có kết quả huấn luyện trong phiên này. Vào Huấn luyện mô hình để chạy thực nghiệm mới.')
    else:
        summary=[]
        for name,item in result['artifacts'].items(): summary.append({'Model':name,**item['metrics']})
        metrics=pd.DataFrame(summary).set_index('Model')
        st.subheader('Các chỉ số trên tập Testing'); st.dataframe(metrics.style.format('{:.4f}'),use_container_width=True)
        st.subheader('Classification Report')
        model_name=st.selectbox('Chọn mô hình',list(result['artifacts']))
        report=pd.DataFrame(result['artifacts'][model_name]['report']).T
        st.dataframe(report.style.format('{:.3f}'),use_container_width=True)
        st.subheader('Confusion Matrix')
        cm=result['artifacts'][model_name]['confusion_matrix']
        fig,ax=plt.subplots(); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASS_ORDER,yticklabels=CLASS_ORDER,ax=ax); ax.set_xlabel('Dự đoán'); ax.set_ylabel('Thực tế'); st.pyplot(fig); plt.close(fig)
        st.subheader('So sánh Macro F1'); fig,ax=plt.subplots(); ax.bar(metrics.index,metrics['Macro F1-score']); ax.set_ylim(0,1); ax.set_ylabel('Macro F1'); st.pyplot(fig); plt.close(fig)
        st.download_button('Tải bảng metrics CSV',metrics.to_csv().encode('utf-8-sig'),'testing_metrics.csv','text/csv')

elif page=='Dự đoán sinh viên':
    st.header('Dự đoán trạng thái học tập')
    st.warning('Chỉ dùng cho minh họa học thuật và hỗ trợ tư vấn. Không dùng dự đoán để từ chối quyền lợi, kỷ luật hoặc đưa ra quyết định bất lợi đối với sinh viên.')
    result=st.session_state.training
    if not result:
        st.info('Cần huấn luyện mô hình trong phiên này trước khi dự đoán.')
    else:
        model_name=st.selectbox('Chọn mô hình dự đoán',list(result['artifacts']))
        mode=st.radio('Cách nhập dữ liệu',['Chọn một dòng từ dataset để minh họa','Tải CSV chứa một hoặc nhiều sinh viên'],horizontal=True)
        if mode.startswith('Chọn'):
            idx=st.number_input('Chỉ số dòng',min_value=0,max_value=len(df)-1,value=0,step=1)
            sample=X.iloc[[int(idx)]]
        else:
            file=st.file_uploader('Tải CSV (cần có đủ 36 cột đặc trưng, không bắt buộc Target)',type=['csv'],key='predict_csv')
            if file:
                sample=pd.read_csv(file,sep=';',encoding='utf-8-sig')
                if 'Target' in sample: sample=sample.drop(columns=['Target'])
                missing=[c for c in X.columns if c not in sample.columns]
                extra=[c for c in sample.columns if c not in X.columns]
                if missing or extra: st.error(f'Thiếu cột: {missing}. Cột không nhận diện: {extra}.'); sample=None
            else: sample=None
        if 'sample' in locals() and sample is not None and st.button('Thực hiện dự đoán',type='primary'):
            model=result['artifacts'][model_name]['model']; pred=model.predict(sample)
            proba=model.predict_proba(sample)
            for i,label in enumerate(pred):
                st.markdown(f'### Mẫu {i+1}: **{label}**')
                probs=dict(zip(model.classes_,proba[i])); st.dataframe(pd.DataFrame({'Lớp':list(probs),'Điểm mô hình':list(probs.values())}).sort_values('Điểm mô hình',ascending=False).style.format({'Điểm mô hình':'{:.2%}'}),use_container_width=True,hide_index=True)
                st.caption(CLASS_INFO.get(label,''))
            st.caption('Điểm mô hình không phải bảo đảm về kết quả thực tế; cần được diễn giải cùng bối cảnh và đánh giá của con người.')

elif page=='Giải thích mô hình':
    st.header('Giải thích nguyên lý hai thuật toán')
    with st.expander('Multilayer Perceptron (MLP)',expanded=True):
        st.markdown('1. **Input:** tiếp nhận 36 thuộc tính.\n2. **StandardScaler:** chuẩn hóa dựa trên tập huấn luyện.\n3. **Hidden layer:** cấu hình thử nghiệm gồm 50 hoặc 100 nơ-ron, ReLU.\n4. **Forward propagation:** tính đầu ra qua các lớp.\n5. **Backpropagation:** cập nhật trọng số để giảm loss.\n6. **Output:** chọn một trong ba lớp.')
        result=st.session_state.training
        if result:
            model=result['artifacts']['MLP']['model']; mlp=model.named_steps['mlp']
            st.write({'hidden_layer_sizes':mlp.hidden_layer_sizes,'activation':mlp.activation,'solver':mlp.solver,'iterations':mlp.n_iter_})
            fig,ax=plt.subplots(); ax.plot(mlp.loss_curve_); ax.set_xlabel('Iteration'); ax.set_ylabel('Loss'); ax.set_title('MLP Loss Curve'); st.pyplot(fig); plt.close(fig)
    with st.expander('Decision Tree'):
        st.markdown('1. Bắt đầu từ nút gốc.\n2. Chọn thuộc tính và ngưỡng phân chia theo Gini hoặc Entropy.\n3. Tiếp tục chia các nút con theo tham số đã tối ưu.\n4. Nút lá biểu diễn lớp dự đoán.')
        result=st.session_state.training
        if result:
            tree=result['artifacts']['Decision Tree']['model']
            imp=pd.Series(tree.feature_importances_,index=X.columns).sort_values(ascending=False).head(15).sort_values()
            st.subheader('15 thuộc tính quan trọng nhất'); fig,ax=plt.subplots(figsize=(8,6)); imp.plot(kind='barh',ax=ax); st.pyplot(fig); plt.close(fig)
    st.info('Feature importance cho biết mức độ mô hình sử dụng thuộc tính, không chứng minh quan hệ nhân quả.')

elif page=='Kiểm định hệ thống':
    st.header('Kiểm định dữ liệu và cấu trúc mô hình')
    checks=validate_dataset(df)
    for name,ok,detail in checks: st.write(('✅' if ok else '⚠️')+' **'+name+'** — '+detail)
    result=st.session_state.training
    if result:
        st.subheader('Kiểm tra cấu trúc pipeline')
        for name,item in result['artifacts'].items():
            ok=validate_model_structure(item['model'],name)
            st.write(('✅' if ok else '❌')+f' {name}: '+('đúng cấu trúc dự kiến' if ok else 'không đúng cấu trúc'))
        st.subheader('Kiểm tra chống rò rỉ dữ liệu')
        st.write('MLP dùng Pipeline(StandardScaler, MLPClassifier), vì vậy scaler được fit riêng trong từng fold huấn luyện. Decision Tree không dùng scaler. Testing chỉ được dùng sau khi chọn được best_estimator_.')
    else: st.info('Huấn luyện mô hình để kiểm tra thêm cấu trúc pipeline đã fit.')
    st.subheader('Giới hạn kiểm định')
    st.write('Các kiểm tra cấu trúc không thay thế đánh giá ngoài mẫu, kiểm định công bằng, kiểm tra drift hoặc xác thực trên dữ liệu của cơ sở đào tạo khác.')
