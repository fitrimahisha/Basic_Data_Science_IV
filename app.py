import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler

# --- 1. Fungsi untuk memuat artefak ---
# Menggunakan st.cache_resource agar artefak hanya dimuat sekali
@st.cache_resource
def load_artifacts():
    # Memuat Scaler
    with open('scaler.pkl', 'rb') as file:
        loaded_scaler = pickle.load(file)

    # Memuat Label Encoders
    with open('label_encoders.pkl', 'rb') as file:
        loaded_label_encoders = pickle.load(file)

    # Memuat Daftar Kolom One-Hot Encoding
    with open('one_hot_colomns.pkl', 'rb') as file:
        loaded_one_hot_columns = pickle.load(file)

    # Memuat Model Gamma Regressor
    with open('model_gamma.pkl', 'rb') as file:
        loaded_model_gamma = pickle.load(file)

    # Definisi kolom yang digunakan untuk scaling numerik (harus sesuai saat training)
    num_cols_for_scaling = ['Usia', 'Durasi_Jam', 'Nilai_Ujian']
    # Definisi kolom yang digunakan untuk label encoding (harus sesuai saat training)
    list_label_enc = ['Pendidikan', 'Jurusan']
    # Definisi kolom yang digunakan untuk one-hot encoding (harus sesuai saat training)
    list_one_hot = ['Jenis_Kelamin', 'Status_Bekerja']

    # Urutan kolom fitur final seperti saat training X_train
    original_feature_cols_order = num_cols_for_scaling + list_label_enc + loaded_one_hot_columns

    return loaded_scaler, loaded_label_encoders, loaded_one_hot_columns, loaded_model_gamma, \
           num_cols_for_scaling, list_label_enc, list_one_hot, original_feature_cols_order

# Muat semua artefak di awal aplikasi
scaler, label_encoders, one_hot_columns_train, model_gamma, \
num_cols_for_scaling, list_label_enc, list_one_hot, original_feature_cols_order = load_artifacts()

# --- 2. Fungsi Preprocessing Data Baru ---
def preprocess_new_data(input_data):
    df_new = pd.DataFrame([input_data])

    # 2.1 Standarisasi Kolom/Feature Jenis Kelamin dan Jurusan (Replikasi langkah training)
    # Tambahkan 'L' dan 'P' agar tidak error jika user langsung memilih opsi tersebut
    mapping_gender = {'Pria': 'L', 'Laki-laki': 'L', 'Wanita': 'P', 'L': 'L', 'P': 'P'}
    df_new['Jenis_Kelamin'] = df_new['Jenis_Kelamin'].replace(mapping_gender).str.strip()
    df_new['Jurusan'] = df_new['Jurusan'].str.lower().str.strip()

    # Pisahkan kolom numerik dan kategorikal untuk preprocessing
    df_new_numerik = df_new[num_cols_for_scaling].copy()

    # Label Encoding
    df_new_label = pd.DataFrame(index=df_new.index)
    for col in list_label_enc:
        # Gunakan encoder yang sudah dilatih sebelumnya
        df_new_label[col] = label_encoders[col].transform(df_new[col])

    # One-Hot Encoding
    df_new_onehot = pd.get_dummies(df_new[list_one_hot], prefix=list_one_hot)
    df_new_onehot = df_new_onehot.astype(int)

    # Pastikan semua kolom one-hot yang diharapkan ada, isi dengan 0 jika tidak ada
    # Ini krusial agar kolom-kolom one-hot sesuai dengan saat training
    for col in one_hot_columns_train:
        if col not in df_new_onehot.columns:
            df_new_onehot[col] = 0
    # Urutkan kolom agar sesuai dengan urutan saat training
    df_new_onehot = df_new_onehot[one_hot_columns_train]

    # Menggabungkan DataFrame Numerik, Label Encoding, dan One Hot Encoding
    df_new_final_raw = pd.concat([df_new_numerik, df_new_label, df_new_onehot], axis=1)

    # Pastikan urutan kolom sesuai dengan X_train saat model dilatih
    df_new_final_raw = df_new_final_raw[original_feature_cols_order]

    # Melakukan Penskalaan Fitur Menggunakan StandardScaler yang Dimuat
    X_new_scaled = scaler.transform(df_new_final_raw)
    X_new = pd.DataFrame(X_new_scaled, columns=original_feature_cols_order)

    return X_new

# --- 3. Aplikasi Streamlit ---
st.title('Prediksi Gaji Awal Lulusan Pelatihan Vokasi')
st.write('Aplikasi ini memprediksi gaji awal (dalam Juta Rupiah) berdasarkan data pelatihan vokasi peserta.')

# --- Input dari Pengguna ---
st.header('Input Data Peserta')

# Input Numerik (dengan batas min/max sesuai data bersih setelah penanganan outlier)
usia = st.number_input('Usia (tahun)', min_value=17.5, max_value=45.6, value=30.0, step=0.1)
durasi_jam = st.number_input('Durasi Pelatihan (Jam)', min_value=37.5, max_value=89.5, value=60.0, step=0.1)
nilai_ujian = st.number_input('Nilai Ujian', min_value=71.2, max_value=100.3, value=85.0, step=0.1)

# Input Kategorikal (menggunakan combobox/select box)
pendidikan_options = label_encoders['Pendidikan'].classes_.tolist()
jurusan_options = label_encoders['Jurusan'].classes_.tolist()
jenis_kelamin_options = ['Laki-laki', 'Wanita'] # Opsi yang ditampilkan ke pengguna
status_bekerja_options = ['Sudah Bekerja', 'Belum Bekerja']

pendidikan = st.selectbox('Pendidikan', options=pendidikan_options, index=0)
jurusan = st.selectbox('Jurusan', options=jurusan_options, index=0)
jenis_kelamin = st.selectbox('Jenis Kelamin', options=jenis_kelamin_options, index=0)
status_bekerja = st.selectbox('Status Bekerja', options=status_bekerja_options, index=0)

# Kumpulkan input dalam sebuah dictionary
user_input = {
    'Pendidikan': pendidikan,
    'Jurusan': jurusan,
    'Jenis_Kelamin': jenis_kelamin,
    'Status_Bekerja': status_bekerja,
    'Usia': usia,
    'Durasi_Jam': durasi_jam,
    'Nilai_Ujian': nilai_ujian
}

# --- Tombol Prediksi ---
if st.button('Prediksi Gaji Awal'):
    # Pra-pemrosesan data input
    processed_input = preprocess_new_data(user_input)

    # Membuat Prediksi
    prediksi_gaji = model_gamma.predict(processed_input)[0]

    st.success(f'### Prediksi Gaji Awal: {prediksi_gaji:.2f} Juta Rupiah')
    st.info('Catatan: Prediksi ini didasarkan pada model yang dilatih dan data input yang Anda berikan.')

st.markdown("--- App created using Streamlit --- ")
