import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Dự đoán Sinh viên Bỏ học", page_icon="🎓", layout="centered")

# Tải mô hình và cấu hình đã lưu từ Colab
model = joblib.load('model_dropout.pkl')
scaler = joblib.load('scaler.pkl')
default_vals = joblib.load('default_values.pkl')
feature_cols = joblib.load('feature_columns.pkl')

st.title("🎓 Hệ thống Cảnh báo Sớm Sinh viên Bỏ học")
st.caption("Mô hình CatBoost trên dữ liệu chuẩn sạch (34 đặc trưng) – Demo Đồ án 1")

ho_ten = st.text_input("Họ và tên sinh viên (tùy chọn)", value="Nguyễn Văn A")

st.subheader("1. Thông tin học tập & tài chính (các biến quan trọng nhất)")
col1, col2 = st.columns(2)

with col1:
    approved_1 = st.number_input("Số môn qua Học kỳ 1", min_value=0, max_value=20, value=5)
    grade_1_10 = st.number_input("Điểm TB Học kỳ 1 (thang 10)", min_value=0.0, max_value=10.0, value=6.5, step=0.1)
    grade_1 = grade_1_10 * 2
    tuition_ok = st.selectbox("Đóng học phí đúng hạn?", options=[1, 0], format_func=lambda x: "Có" if x == 1 else "Chưa")
    age = st.number_input("Tuổi khi nhập học", min_value=17, max_value=70, value=19)

with col2:
    approved_2 = st.number_input("Số môn qua Học kỳ 2", min_value=0, max_value=20, value=5)
    grade_2_10 = st.number_input("Điểm TB Học kỳ 2 (thang 10)", min_value=0.0, max_value=10.0, value=6.0, step=0.1)
    grade_2 = grade_2_10 * 2
    scholarship = st.selectbox("Có học bổng không?", options=[0, 1], format_func=lambda x: "Có" if x == 1 else "Không")
    debtor = st.selectbox("Đang nợ học phí?", options=[0, 1], format_func=lambda x: "Có" if x == 1 else "Không")

st.info("💡 Bạn cứ nhập điểm theo **thang 10** — hệ thống sẽ tự động quy đổi sang **thang 20** (nhân 2) trước khi đưa vào mô hình dự đoán.")

# Gán sẵn giá trị mặc định cho đủ 34 cột
input_data = default_vals.copy()

# Mục mở rộng nếu muốn chỉnh các biến phụ còn lại
main_keys = {
    'Curricular units 1st sem (approved)', 'Curricular units 1st sem (grade)',
    'Curricular units 2nd sem (approved)', 'Curricular units 2nd sem (grade)',
    'Tuition fees up to date', 'Scholarship holder', 'Debtor', 'Age at enrollment'
}
with st.expander("⚙️ Tùy chỉnh thêm các biến phụ còn lại (đủ 34 biến)"):
    other_cols = [c for c in feature_cols if c not in main_keys]
    for c in other_cols:
        input_data[c] = st.number_input(c, value=float(default_vals[c]), key=c)

if st.button("🔮 Dự đoán tình trạng học tập", type="primary", use_container_width=True):
    mapping = {
        'Curricular units 1st sem (approved)': approved_1,
        'Curricular units 1st sem (grade)': grade_1,
        'Curricular units 2nd sem (approved)': approved_2,
        'Curricular units 2nd sem (grade)': grade_2,
        'Tuition fees up to date': tuition_ok,
        'Scholarship holder': scholarship,
        'Debtor': debtor,
        'Age at enrollment': age
    }
    for k, v in mapping.items():
        if k in input_data:
            input_data[k] = v

    df_input = pd.DataFrame([input_data])[feature_cols]
    X_scaled = scaler.transform(df_input)
    prob = model.predict_proba(X_scaled)[0]

    prob_grad = prob[0] * 100
    prob_drop = prob[1] * 100

    st.divider()
    st.subheader(f"📊 Kết quả dự đoán cho: {ho_ten}")

    c1, c2 = st.columns(2)
    c1.metric("✅ Khả năng Hoàn thành / Tốt nghiệp", f"{prob_grad:.2f}%")
    c2.metric("⚠️ Nguy cơ Bỏ học", f"{prob_drop:.2f}%")

    st.progress(int(prob_drop))

    if prob_drop >= 50:
        st.error(f"**Cảnh báo cao:** Sinh viên **{ho_ten}** có nguy cơ bỏ học **{prob_drop:.2f}%**. Đề xuất cố vấn học tập liên hệ hỗ trợ sớm.")
    else:
        st.success(f"**An toàn:** Sinh viên **{ho_ten}** có khả năng hoàn thành chương trình cao (**{prob_grad:.2f}%**).")
    