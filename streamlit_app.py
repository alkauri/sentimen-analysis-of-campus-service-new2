import io # ✅ SUDAH DITAMBAHKAN
import os
from typing import Optional

os.environ["MPLBACKEND"] = "agg"
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ✅ TAMBAHAN: Import library untuk GPU & Model
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TextClassificationPipeline

# Import metrik untuk validasi manual
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Reuse functions from the CLI script
from sentiment_analysis import (
    preprocess_series,
    ensure_label_column,
    train_and_evaluate_ml,
    # try_load_indobert_pipeline, # ❌ Kita ganti pakai loader internal GPU
    predict_with_bert,
    clean_text,
    compile_regex_patterns
)

st.set_page_config(page_title="Analisis Sentimen Layanan Kampus", layout="wide")
st.title("🎓 Analisis Sentimen Layanan Kampus (Indonesia)")
st.caption("Unggah CSV tweet/ulasan Anda, pilih kolom, dan jalankan klasifikasi sentimen.")

# ✅ TAMBAHAN: Cek GPU Otomatis & Tampilkan di Sidebar
device_id = 0 if torch.cuda.is_available() else -1
device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

if torch.cuda.is_available():
    st.sidebar.success(f"🚀 GPU Aktif: {device_name}")
else:
    st.sidebar.warning("🐢 Menggunakan CPU (GPU tidak terdeteksi)")

# ✅ TAMBAHAN: Fallback Cache untuk Model (Supaya tidak error di Streamlit versi lama)
if hasattr(st, "cache_resource"):
    cache_resource_func = st.cache_resource
elif hasattr(st, "experimental_singleton"):
    cache_resource_func = st.experimental_singleton
else:
    def cache_resource_func(show_spinner=False):
        return st.cache(allow_output_mutation=True, show_spinner=show_spinner)

# ✅ fallback supaya support streamlit lama maupun baru (untuk Data)
cache_func = getattr(st, "cache_data", st.cache)

# ✅ FUNGSI LOADER INDOBERT OTOMATIS GPU
@cache_resource_func(show_spinner=False)
def load_indobert_gpu():
    try:
        model_id = "w11wo/indonesian-roberta-base-sentiment-classifier"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
        
        # device=device_id akan memaksa pakai GPU jika terdeteksi (0) atau CPU (-1)
        pipe = TextClassificationPipeline(
            model=model, 
            tokenizer=tokenizer, 
            top_k=1, 
            device=device_id 
        )
        return pipe
    except Exception as e:
        return None

@cache_func(show_spinner=False)
def load_csv(file) -> pd.DataFrame:
    return pd.read_csv(file)

def render_cm(cm: np.ndarray):
    """Render confusion matrix with better styling"""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Neutral", "Positive"],
        yticklabels=["Negative", "Neutral", "Positive"],
        ax=ax,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Confusion Matrix", fontsize=14, fontweight='bold')
    ax.set_xlabel("Prediksi", fontsize=12)
    ax.set_ylabel("Aktual", fontsize=12)
    plt.tight_layout()
    st.pyplot(fig)

def render_distribution(labels: pd.Series, title: str):
    """Render sentiment distribution with better styling"""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    counts = labels.value_counts()
    colors = ["#d9534f", "#f0ad4e", "#5cb85c"]  # Red, Orange, Green
    
    # Pastikan urutan bar selalu Neg, Neu, Pos
    order = ["negative", "neutral", "positive"]
    counts_ordered = [counts.get(label, 0) for label in order]

    bars = ax.bar(
        [label.capitalize() for label in order], 
        counts_ordered,
        color=colors,
        alpha=0.8,
        edgecolor='black',
        linewidth=1
    )
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Sentimen", fontsize=12)
    ax.set_ylabel("Jumlah", fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

# ==============================================
# Session state setup
# ==============================================
if "df" not in st.session_state:
    st.session_state.df = None
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "text_col" not in st.session_state:
    st.session_state.text_col = None
if "label_col" not in st.session_state:
    st.session_state.label_col = "(tanpa label)"
if "model_choice" not in st.session_state:
    st.session_state.model_choice = "lr"
if "test_size" not in st.session_state:
    st.session_state.test_size = 0.2

# ==============================================
# File upload section
# ==============================================
st.subheader("📁 Upload Dataset")
uploaded = st.file_uploader(
    "Pilih file CSV yang berisi data tweet/ulasan tentang layanan kampus",
    type=["csv"],
    help="File CSV harus mengandung kolom teks untuk dianalisis"
)

col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
with col_btn1:
    sample_btn = st.button("📊 Gunakan dataset dummy", help="Gunakan file unib.csv jika tersedia")
with col_btn2:
    clear_btn = st.button("🗑️ Bersihkan dataset", help="Hapus dataset dari memori")

if uploaded is not None:
    try:
        with st.spinner("Memuat CSV..."):
            st.session_state.df = load_csv(uploaded)
        st.success(f"✅ CSV berhasil dimuat! Jumlah baris: {len(st.session_state.df)}")
    except Exception as e:
        st.error(f"❌ Gagal membaca CSV: {e}")
elif sample_btn:
    dummy_path = os.path.join(os.getcwd(), "unib.csv")
    if os.path.exists(dummy_path):
        try:
            st.session_state.df = pd.read_csv(dummy_path)
            st.info(f"📊 Menggunakan dataset dummy: unib.csv ({len(st.session_state.df)} baris)")
        except Exception as e:
            st.error(f"❌ Gagal membaca file dummy: {e}")
    else:
        st.error("❌ File dummy unib.csv tidak ditemukan di folder proyek.")
elif clear_btn:
    st.session_state.df = None
    st.session_state.text_col = None
    st.session_state.label_col = "(tanpa label)"
    st.session_state.model_choice = "lr"
    st.session_state.test_size = 0.2
    st.info("🗑️ Dataset dibersihkan dari memori.")

df: Optional[pd.DataFrame] = st.session_state.df

# ==============================================
# Main workflow
# ==============================================
if df is not None:
    st.subheader("👀 Pratinjau Data")
    
    # Show dataset info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Jumlah Baris", len(df))
    with col2:
        st.metric("Jumlah Kolom", len(df.columns))
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    
    # Show column types
    with st.expander("ℹ️ Informasi Kolom"):
        col_info = pd.DataFrame({
            'Kolom': df.columns,
            'Tipe Data': df.dtypes,
            'Contoh Data': [str(df[col].iloc[0]) if len(df) > 0 else "N/A" for col in df.columns]
        }).astype(str)
        st.dataframe(col_info)
        
    st.dataframe(df.head(10))

    st.subheader("⚙️ Konfigurasi Analisis")
    with st.form("pengaturan"):
        col1, col2 = st.columns(2)
        
        with col1:
            text_col_options = list(df.columns)
            text_default = 0
            if "content" in df.columns:
                text_default = text_col_options.index("content")
            elif "text" in df.columns:
                text_default = text_col_options.index("text")
            elif "tweet" in df.columns:
                text_default = text_col_options.index("tweet")
                
            text_col = st.selectbox(
                "📝 Pilih kolom teks",
                options=text_col_options,
                index=text_default,
                help="Kolom yang berisi teks untuk dianalisis sentimennya"
            )
            
            label_options = ["(tanpa label)"] + list(df.columns)
            label_default = 0
            if "label" in df.columns:
                label_default = label_options.index("label")
            elif "sentiment" in df.columns:
                label_default = label_options.index("sentiment")
                
            label_col = st.selectbox(
                "🏷️ Pilih kolom label (opsional)",
                options=label_options,
                index=label_default,
                help="Kolom berisi label sentimen untuk mode training atau validasi IndoBERT"
            )
        
        with col2:
            model_choice = st.selectbox(
                "🤖 Pilih model",
                options=["lr", "nb", "bert"],
                index=["lr", "nb", "bert"].index(st.session_state.model_choice),
                help="lr=Logistic Regression, nb=Naive Bayes, bert=IndoBERT pra-latih",
                format_func=lambda x: {
                    "lr": "Logistic Regression",
                    "nb": "Naive Bayes", 
                    "bert": "IndoBERT (Pra-latih)"
                }[x]
            )
            
            test_size = st.slider(
                "📊 Ukuran test set",
                min_value=0.1,
                max_value=0.4,
                value=st.session_state.test_size,
                step=0.05,
                help="Proporsi data untuk testing (hanya untuk mode training)"
            )

        run = st.form_submit_button("🚀 Jalankan Analisis")

    st.session_state.text_col = text_col
    st.session_state.label_col = label_col
    st.session_state.model_choice = model_choice
    st.session_state.test_size = test_size

    # ==========================================
    # LOGIKA BARU: PROSES & SIMPAN KE MEMORI
    # ==========================================
    if run:
        # Cek kolom teks
        if text_col not in df.columns:
            st.error("❌ Kolom teks tidak ditemukan.")
            st.stop()

        texts_raw_str = df[text_col].astype(str)
        
        # --- 1. PREPROCESSING PINTAR ---
        if model_choice == "bert":
            st.info("ℹ️ Mode IndoBERT: Melakukan pembersihan teks ringan (tanpa stemming).")
            with st.spinner("Membersihkan noise data..."):
                regexes = compile_regex_patterns()
                # ✅ FILTER: Hapus amp dan spasi berlebih
                def custom_clean(text):
                    t = clean_text(text, regexes)
                    t = t.replace("amp", "")
                    t = ' '.join(t.split())
                    return t
                texts_proc = texts_raw_str.apply(custom_clean)
        else:
            with st.spinner("🔄 Preprocessing lengkap (cleaning + stemming)..."):
                texts_proc = preprocess_series(texts_raw_str)
        
        # ✅ FILTER: Hapus kosong & teks pendek (< 3 kata)
        texts_proc = texts_proc.replace(r'^\s*$', np.nan, regex=True)
        is_long_enough = texts_proc.apply(lambda x: isinstance(x, str) and len(x.split()) >= 3)
        texts_proc = texts_proc[is_long_enough]
        
        valid_texts = texts_proc.dropna()
        
        if valid_texts.empty:
            st.warning("Tidak ada teks valid untuk dianalisis (semua terlalu pendek/kosong).")
            st.stop()

        # Sinkronisasi: Paksa tabel utama (df) membuang baris yang teksnya kosong
        df = df.loc[valid_texts.index]

        # Cek apakah ini mode training (LR/NB dengan label)
        use_label = label_col != "(tanpa label)" and label_col in df.columns and model_choice in {"lr", "nb"}
        
        results = {} # Container hasil

        # --- 2. TRAINING (Mode LR/NB) ---
        if use_label:
            labels_norm, _ = ensure_label_column(df[label_col])
            mask = labels_norm.notna() & texts_proc.notna()
            texts_use = texts_proc[mask]
            labels_use = labels_norm[mask]

            if labels_use.nunique() < 2:
                st.warning("⚠️ Label < 2 kelas. Beralih ke inferensi (BERT).")
                use_label = False
            else:
                with st.spinner("🔄 Melatih model..."):
                    model, vectorizer, _, _, report_dict, cm = train_and_evaluate_ml(
                        texts_use, labels_use, model_name=model_choice, test_size=test_size
                    )
                
                with st.spinner("🔄 Prediksi data..."):
                    vec_all = vectorizer.fit_transform(texts_proc) 
                    model.fit(vec_all, labels_use.reindex(texts_proc.index, fill_value=labels_use.mode().iloc[0]))
                    preds_all = model.predict(vec_all)

                results['mode'] = 'training'
                results['report'] = report_dict
                results['cm'] = cm
                results['preds'] = preds_all
                results['df_out'] = df.copy()
                results['df_out']["sentimen"] = preds_all

        # --- 3. INFERENSI (Mode IndoBERT/Tanpa Label) ---
        if not use_label:
            if model_choice == "bert":
                # ✅ PANGGIL LOADER GPU
                with st.spinner(f"🔄 Memuat IndoBERT ({device_name})..."):
                    pipe = load_indobert_gpu() # Panggil fungsi baru
                    
                    if pipe is None:
                        st.error("❌ Gagal memuat IndoBERT.")
                        st.stop()
                    
                    preds = predict_with_bert(pipe, valid_texts.tolist())
            else:
                 # Jika LR/NB tapi tidak ada label
                 st.error("Untuk LR/NB wajib pilih kolom label. Gunakan IndoBERT jika tidak ada label.")
                 st.stop()

            df_out = df.copy()
            tmp_sentiment = pd.Series(index=df.index, dtype=object)
            tmp_sentiment.loc[valid_texts.index] = preds
            df_out["sentimen"] = tmp_sentiment
            
            # Hapus baris yang kosong hasilnya (NA)
            df_out = df_out.dropna(subset=["sentimen"])

            results['mode'] = 'inference'
            results['df_out'] = df_out

            # 🔥 TAMBAHAN LOGIKA VALIDASI INDOBERT 🔥
            # Jika user pilih BERT + Ada kolom label -> Hitung Akurasi
            if model_choice == "bert" and label_col != "(tanpa label)" and label_col in df.columns:
                try:
                    # Ambil label asli & normalisasi
                    labels_norm, _ = ensure_label_column(df[label_col])
                    
                    # Align data (karena df_out mungkin sudah di-dropna)
                    # Kita pakai df (yg sudah disinkron dengan valid_texts)
                    y_true = labels_norm
                    y_pred = pd.Series(preds, index=df.index)
                    
                    # Filter hanya yang labelnya valid (tidak NaN)
                    mask_valid = y_true.notna()
                    y_true_final = y_true[mask_valid]
                    y_pred_final = y_pred[mask_valid]
                    
                    if len(y_true_final) > 0:
                        report_dict = classification_report(y_true_final, y_pred_final, output_dict=True, zero_division=0)
                        cm = confusion_matrix(y_true_final, y_pred_final, labels=["negative", "neutral", "positive"])
                        
                        # Tampilkan hasil validasi seolah-olah hasil training
                        results['mode'] = 'training' 
                        results['report'] = report_dict
                        results['cm'] = cm
                except Exception as e:
                    st.warning(f"Gagal menghitung metrik validasi: {e}")
        
        # SIMPAN HASIL KE SESSION STATE
        results['text_col'] = text_col 
        st.session_state.analysis_results = results

    # ==========================================
    # TAMPILKAN HASIL DARI MEMORI
    # ==========================================
    if st.session_state.analysis_results is not None:
        res = st.session_state.analysis_results
        df_final = res['df_out']
        
        # Jika mode training ATAU validasi IndoBERT, tampilkan metrik
        if res.get('mode') == 'training':
            st.subheader("🎯 Hasil Evaluasi Model (Akurasi)")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Akurasi Total", f"{res['report'].get('accuracy', 0):.4f}")
                metrics = []
                for lbl in ["negative", "neutral", "positive"]:
                    if lbl in res['report']:
                        metrics.append({
                            "Sentimen": lbl, 
                            "Precision": f"{res['report'][lbl]['precision']:.3f}",
                            "Recall": f"{res['report'][lbl]['recall']:.3f}",
                            "F1-Score": f"{res['report'][lbl]['f1-score']:.3f}"
                        })
                st.dataframe(pd.DataFrame(metrics)) # ✅ use_container_width DIHAPUS agar kompatibel
            with col2:
                render_cm(res['cm'])
        
        st.subheader("📊 Hasil Analisis Sentimen")
        render_distribution(df_final["sentimen"], "Distribusi Sentimen")

        # --- BAGIAN DOWNLOAD ---
        st.subheader("💾 Download Hasil")
        csv_buf = io.StringIO()
        
        target_text_col = res['text_col']
        df_download = df_final[[target_text_col, "sentimen"]]
        df_download.to_csv(csv_buf, index=False)
        
        col1, col2 = st.columns([1, 3])
        with col1:
            st.download_button(
                "📁 Download CSV",
                data=csv_buf.getvalue(),
                file_name="hasil_sentimen_bersih.csv",
                mime="text/csv",
                help="Download dataset bersih (Hanya Teks & Label)"
            )
        with col2:
            st.info(f"File siap! {len(df_download)} baris. Hanya kolom '{target_text_col}' dan 'sentimen'.")

        st.subheader("👁️ Contoh Data")
        st.dataframe(df_download.head(10))

else:
    st.subheader("📋 Cara Penggunaan")
    st.markdown("""
    1. **Untuk Validasi Akurasi (Bab IV):** Upload file 200 sampel (ada kolom label), pilih model **IndoBERT**, pilih kolom label.
    2. **Untuk Analisis (Dashboard):** Upload file kampus (tanpa label), pilih model **IndoBERT**, kosongkan kolom label.
    """)