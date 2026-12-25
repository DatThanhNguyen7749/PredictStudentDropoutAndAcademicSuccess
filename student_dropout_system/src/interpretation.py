CLASS_INFO = {
 'Dropout': 'Sinh viên thuộc nhóm bỏ học trong dữ liệu gán nhãn.',
 'Enrolled': 'Sinh viên vẫn đang theo học trong dữ liệu gán nhãn.',
 'Graduate': 'Sinh viên thuộc nhóm đã tốt nghiệp trong dữ liệu gán nhãn.'
}

def explain_prediction(label, probabilities):
    ranked = sorted(probabilities.items(), key=lambda x:x[1], reverse=True)
    return {'label':label,'confidence':ranked[0][1], 'ranking':ranked,
            'note':'Xác suất là đầu ra của mô hình đã huấn luyện, không phải xác suất chắc chắn trong thực tế. Kết quả chỉ phục vụ tham khảo và hỗ trợ tư vấn.'}
