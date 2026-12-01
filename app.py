
import streamlit as st
import tensorflow as tf
import joblib
import numpy as np
import pandas as pd
from PIL import Image

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PlantVision AI",
    page_icon="🌿",
    layout="wide"
)

# ==========================================
# CUSTOM STYLE
# ==========================================

st.markdown("""
<style>
    .main {
        background-color: #f8faf9;
    }
    .block-container {
        padding-top: 2rem;
    }
    [data-testid="stSidebar"] {
        background-color: #eaf3ed;
    }
    h1, h2, h3 {
        color: #245c3a;
    }
    .subtitle {
        color: #64748b;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL AND ENCODERS
# ==========================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "best_model.keras",
        compile=False
    )

    species_encoder = joblib.load("species_encoder.pkl")
    disease_encoder = joblib.load("disease_encoder.pkl")

    return model, species_encoder, disease_encoder


model, species_encoder, disease_encoder = load_model()

SPECIES_CLASSES = species_encoder.classes_
DISEASE_CLASSES = disease_encoder.classes_

THRESHOLD = 0.70

# ==========================================
# DISEASE INFORMATION
# ==========================================

DISEASE_INFO = {
    "Apple_scab": {
        "name": "Apple Scab",
        "plant": "Apple",
        "cause": "Jamur Venturia inaequalis.",
        "symptoms": "Muncul bercak berwarna hijau zaitun hingga cokelat gelap pada daun. Daun dapat menguning dan gugur.",
        "treatment": "Pangkas dan buang daun terinfeksi, bersihkan sisa tanaman, tingkatkan sirkulasi udara, dan gunakan fungisida sesuai rekomendasi."
    },

    "Bacterial_spot": {
        "name": "Bacterial Spot",
        "plant": "Pepper / Tomato",
        "cause": "Bakteri kelompok Xanthomonas.",
        "symptoms": "Bercak kecil berwarna gelap pada daun, terkadang memiliki bagian tengah yang mengering. Infeksi dapat menyebabkan daun gugur.",
        "treatment": "Gunakan benih sehat, hindari penyiraman dari atas daun, buang bagian terinfeksi, dan terapkan sanitasi lahan."
    },

    "Black_rot": {
        "name": "Black Rot",
        "plant": "Grape",
        "cause": "Jamur Guignardia bidwellii.",
        "symptoms": "Bercak cokelat pada daun dengan titik-titik hitam kecil. Buah dapat mengering dan berubah menjadi seperti mumi.",
        "treatment": "Buang buah dan daun terinfeksi, pangkas bagian tanaman yang sakit, dan gunakan fungisida sesuai rekomendasi."
    },

    "Cedar_apple_rust": {
        "name": "Cedar Apple Rust",
        "plant": "Apple",
        "cause": "Jamur Gymnosporangium juniperi-virginianae.",
        "symptoms": "Bercak berwarna kuning hingga jingga pada permukaan daun. Pada perkembangan lanjut dapat muncul struktur seperti tabung di bagian bawah daun.",
        "treatment": "Pangkas bagian terinfeksi, kurangi sumber inokulum, dan gunakan varietas tahan serta fungisida sesuai rekomendasi."
    },

    "Cercospora_leaf_spot Gray_leaf_spot": {
        "name": "Cercospora Leaf Spot / Gray Leaf Spot",
        "plant": "Corn",
        "cause": "Jamur Cercospora zeae-maydis atau spesies terkait.",
        "symptoms": "Muncul lesi memanjang berwarna abu-abu hingga cokelat pada daun jagung.",
        "treatment": "Gunakan varietas tahan, lakukan rotasi tanaman, kelola sisa tanaman, dan gunakan fungisida bila diperlukan."
    },

    "Common_rust_": {
        "name": "Common Rust",
        "plant": "Corn",
        "cause": "Jamur Puccinia sorghi.",
        "symptoms": "Muncul pustula kecil berwarna cokelat kemerahan pada permukaan daun.",
        "treatment": "Gunakan varietas jagung tahan karat, pantau perkembangan penyakit, dan gunakan fungisida sesuai rekomendasi."
    },

    "Early_blight": {
        "name": "Early Blight",
        "plant": "Potato / Tomato",
        "cause": "Jamur Alternaria solani.",
        "symptoms": "Bercak cokelat dengan pola lingkaran konsentris seperti target. Biasanya dimulai dari daun yang lebih tua.",
        "treatment": "Buang daun terinfeksi, lakukan rotasi tanaman, hindari daun terlalu basah, dan gunakan fungisida sesuai rekomendasi."
    },

    "Esca_(Black_Measles)": {
        "name": "Esca (Black Measles)",
        "plant": "Grape",
        "cause": "Kompleks beberapa jamur patogen pada jaringan kayu tanaman anggur.",
        "symptoms": "Daun menunjukkan pola belang dengan bagian tengah mengering. Buah dapat memperlihatkan bercak gelap.",
        "treatment": "Pangkas bagian kayu yang terinfeksi, hindari luka pemangkasan berlebihan, dan lakukan sanitasi alat."
    },

    "Haunglongbing_(Citrus_greening)": {
        "name": "Huanglongbing (Citrus Greening)",
        "plant": "Orange / Citrus",
        "cause": "Bakteri Candidatus Liberibacter spp. yang ditularkan oleh serangga Asian citrus psyllid.",
        "symptoms": "Daun menguning tidak merata, tulang daun tampak lebih hijau, buah kecil dan bentuknya tidak simetris.",
        "treatment": "Gunakan bibit bebas penyakit, kendalikan serangga vektor, buang pohon terinfeksi sesuai pedoman perlindungan tanaman, dan lakukan pemantauan."
    },

    "Late_blight": {
        "name": "Late Blight",
        "plant": "Potato / Tomato",
        "cause": "Oomycete Phytophthora infestans.",
        "symptoms": "Bercak basah berwarna cokelat kehitaman yang berkembang cepat. Pada kondisi lembap dapat muncul lapisan putih di bagian bawah daun.",
        "treatment": "Segera singkirkan jaringan terinfeksi, hindari kelembapan berlebih, gunakan varietas tahan, dan aplikasikan fungisida yang direkomendasikan."
    },

    "Leaf_Mold": {
        "name": "Leaf Mold",
        "plant": "Tomato",
        "cause": "Jamur Passalora fulva.",
        "symptoms": "Bercak kekuningan pada permukaan atas daun dan lapisan berwarna hijau zaitun hingga keabu-abuan pada bagian bawah.",
        "treatment": "Tingkatkan ventilasi, kurangi kelembapan, hindari membasahi daun, dan buang bagian terinfeksi."
    },

    "Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "name": "Leaf Blight (Isariopsis Leaf Spot)",
        "plant": "Grape",
        "cause": "Jamur Pseudocercospora vitis.",
        "symptoms": "Muncul bercak cokelat hingga gelap pada daun, terkadang dikelilingi area kekuningan.",
        "treatment": "Pangkas daun terinfeksi, jaga kebersihan kebun, tingkatkan sirkulasi udara, dan gunakan fungisida sesuai rekomendasi."
    },

    "Leaf_scorch": {
        "name": "Leaf Scorch",
        "plant": "Strawberry",
        "cause": "Jamur Diplocarpon earlianum.",
        "symptoms": "Bercak kecil berwarna ungu kemerahan pada daun yang dapat berkembang menjadi area cokelat seperti terbakar.",
        "treatment": "Buang daun sakit, gunakan bibit sehat, jaga sanitasi kebun, dan gunakan varietas tahan."
    },

    "Northern_Leaf_Blight": {
        "name": "Northern Leaf Blight",
        "plant": "Corn",
        "cause": "Jamur Exserohilum turcicum.",
        "symptoms": "Lesi panjang berbentuk cerutu dengan warna abu-abu kehijauan hingga cokelat pada daun jagung.",
        "treatment": "Gunakan varietas tahan, lakukan rotasi tanaman, kelola sisa tanaman, dan gunakan fungisida bila diperlukan."
    },

    "Powdery_mildew": {
        "name": "Powdery Mildew",
        "plant": "Grape",
        "cause": "Jamur kelompok Erysiphales, termasuk Erysiphe necator.",
        "symptoms": "Muncul lapisan putih seperti tepung pada permukaan daun, batang, atau buah.",
        "treatment": "Pangkas bagian yang terlalu rimbun, tingkatkan sirkulasi udara, dan gunakan fungisida yang sesuai."
    },

    "Septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "plant": "Tomato",
        "cause": "Jamur Septoria lycopersici.",
        "symptoms": "Bercak kecil berbentuk bulat dengan bagian tengah berwarna abu-abu dan tepi gelap. Sering muncul pada daun bagian bawah.",
        "treatment": "Buang daun terinfeksi, hindari penyiraman dari atas, lakukan rotasi tanaman, dan jaga sanitasi kebun."
    },

    "Spider_mites Two-spotted_spider_mite": {
        "name": "Spider Mites (Two-spotted Spider Mite)",
        "plant": "Bean",
        "cause": "Tungau Tetranychus urticae.",
        "symptoms": "Daun menunjukkan bintik-bintik kuning kecil, tampak belang, dan dapat disertai jaring halus pada bagian bawah daun.",
        "treatment": "Pantau bagian bawah daun, kendalikan tungau dengan metode pengendalian terpadu, dan gunakan akarisida bila diperlukan."
    },

    "Target_Spot": {
        "name": "Target Spot",
        "plant": "Tomato",
        "cause": "Jamur Corynespora cassiicola.",
        "symptoms": "Bercak cokelat dengan lingkaran konsentris menyerupai sasaran pada daun.",
        "treatment": "Buang daun terinfeksi, kurangi kelembapan, tingkatkan ventilasi, dan gunakan fungisida sesuai rekomendasi."
    },

    "Tomato_Yellow_Leaf_Curl_Virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "plant": "Tomato",
        "cause": "Infeksi Tomato yellow leaf curl virus (TYLCV) yang ditularkan oleh kutu kebul.",
        "symptoms": "Daun menggulung ke atas, menguning, ukuran daun mengecil, dan pertumbuhan tanaman terhambat.",
        "treatment": "Gunakan bibit sehat, kendalikan kutu kebul, singkirkan tanaman terinfeksi, dan gunakan varietas tahan."
    },

    "Tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "plant": "Tomato",
        "cause": "Infeksi Tomato mosaic virus (ToMV).",
        "symptoms": "Daun menunjukkan pola belang hijau muda dan hijau tua, bentuk daun dapat berubah, serta pertumbuhan tanaman terganggu.",
        "treatment": "Gunakan benih sehat, sanitasi alat, cabut tanaman terinfeksi, dan hindari menyentuh tanaman sehat setelah menangani tanaman sakit."
    },

    "healthy": {
        "name": "Healthy (Sehat)",
        "plant": "Berbagai tanaman",
        "cause": "Tidak ditemukan indikasi penyakit berdasarkan kelas sehat pada dataset.",
        "symptoms": "Daun secara visual tampak normal, tanpa gejala penyakit yang dikenali oleh model.",
        "treatment": "Pertahankan penyiraman, pemupukan, sanitasi, dan pemantauan tanaman secara rutin."
    }
}


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def format_label(label):
    return str(label).replace("_", " ").strip()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌿 PlantVision AI")
st.sidebar.caption("AI-Based Plant Disease Detection")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGASI",
    [
        "🏠 Dashboard",
        "📚 Informasi Penyakit",
        "🔬 Deteksi Penyakit"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Multi-Output Convolutional Neural Network")
st.sidebar.caption("14 Species | 21 Disease Classes")


# ==========================================
# PAGE 1: DASHBOARD
# ==========================================

if page == "🏠 Dashboard":

    st.title("🌿 Dashboard")
    st.markdown(
        '<p class="subtitle">Overview sistem klasifikasi spesies dan penyakit tanaman.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    # Performance metrics
    st.subheader("📊 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Plant Species", len(SPECIES_CLASSES))

    with col2:
        st.metric("Disease Classes", len(DISEASE_CLASSES))

    with col3:
        st.metric("Species Accuracy", "93.90%")

    with col4:
        st.metric("Disease Accuracy", "82.81%")

    st.caption(
        "Akurasi berasal dari hasil evaluasi model pada dataset testing."
    )

    st.divider()

    # Model specifications
    st.subheader("🤖 Model Specifications")

    model_data = {
        "Komponen": [
            "Nama Model",
            "Arsitektur",
            "Jenis Klasifikasi",
            "Input Image",
            "Preprocessing",
            "Species Output",
            "Disease Output",
            "Activation Output",
            "Confidence Threshold",
            "Dataset"
        ],
        "Spesifikasi": [
            "PlantVision AI",
            "Convolutional Neural Network (CNN)",
            "Multi-Output Classification",
            "224 × 224 × 3 pixels",
            "RGB Normalization (/255)",
            "14 Classes",
            "21 Classes",
            "Softmax",
            "70%",
            "PlantVillage Dataset"
        ]
    }

    st.dataframe(
        pd.DataFrame(model_data),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Dataset distribution
    st.subheader("📁 Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Training", "38,013")

    with col2:
        st.metric("Validation", "8,146")

    with col3:
        st.metric("Testing", "8,146")

    st.divider()

    # Species list
    st.subheader("🌱 Plant Species Classes")

    species_columns = st.columns(3)

    for i, species in enumerate(SPECIES_CLASSES):
        with species_columns[i % 3]:
            st.markdown(f"• {format_label(species)}")

    st.divider()

    # Disease list
    st.subheader("🦠 Disease Classes")

    disease_columns = st.columns(2)

    for i, disease in enumerate(DISEASE_CLASSES):
        with disease_columns[i % 2]:
            st.markdown(f"• {format_label(disease)}")

    st.divider()

    st.info(
        "PlantVision AI menggunakan satu model CNN dengan dua output "
        "untuk mengidentifikasi spesies tanaman dan kondisi penyakit daun."
    )


# ==========================================
# PAGE 2: DISEASE INFORMATION
# ==========================================

elif page == "📚 Informasi Penyakit":

    st.title("📚 Informasi Penyakit Tanaman")

    st.markdown(
        '<p class="subtitle">Pelajari gejala, penyebab, dan penanganan penyakit tanaman.</p>',
        unsafe_allow_html=True
    )

    st.divider()

    disease_options = list(DISEASE_CLASSES)

    selected_disease = st.selectbox(
        "Pilih kelas penyakit",
        disease_options,
        format_func=lambda x: DISEASE_INFO.get(
            str(x), {"name": format_label(x)}
        )["name"]
    )

    info = DISEASE_INFO.get(
        str(selected_disease),
        {
            "name": format_label(selected_disease),
            "plant": "Periksa kelas spesies terkait",
            "cause": "Informasi penyebab belum tersedia.",
            "symptoms": "Informasi gejala belum tersedia.",
            "treatment": "Lakukan pemeriksaan lebih lanjut dan konsultasikan dengan ahli perlindungan tanaman."
        }
    )

    st.divider()

    st.subheader(f"🦠 {info['name']}")

    st.markdown(f"**Tanaman terkait:** {info['plant']}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔍 Gejala Penyakit")
        st.write(info["symptoms"])

    with col2:
        st.markdown("### 🧬 Penyebab")
        st.write(info["cause"])

    st.divider()

    st.markdown("### 💊 Solusi dan Penanganan")

    st.success(info["treatment"])

    st.divider()

    st.caption(
        "Informasi ini merupakan panduan umum. Gejala visual dapat menyerupai "
        "penyakit lain sehingga diagnosis lapangan tetap diperlukan."
    )


# ==========================================
# PAGE 3: DISEASE DETECTION
# ==========================================

elif page == "🔬 Deteksi Penyakit":

    st.title("🔬 Deteksi Penyakit Tanaman")

    st.markdown(
        '<p class="subtitle">AI-Based Plant Species and Disease Detection</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload gambar daun untuk mendeteksi spesies dan kondisi penyakit tanaman."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "📷 Upload gambar daun",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        img = Image.open(uploaded_file).convert("RGB")

        st.image(
            img,
            caption="Gambar yang diuji",
            use_container_width=True
        )

        if st.button(
            "🔍 ANALISIS GAMBAR",
            use_container_width=True
        ):

            with st.spinner("Model sedang menganalisis gambar..."):

                resized = img.resize((224, 224))

                x = np.array(
                    resized,
                    dtype=np.float32
                ) / 255.0

                x = np.expand_dims(x, axis=0)

                predictions = model.predict(x, verbose=0)

                outputs = dict(
                    zip(model.output_names, predictions)
                )

                species_probs = outputs["species_output"][0]
                disease_probs = outputs["disease_output"][0]

                species_idx = np.argmax(species_probs)
                disease_idx = np.argmax(disease_probs)

                species_name = species_encoder.inverse_transform(
                    [species_idx]
                )[0]

                disease_name = disease_encoder.inverse_transform(
                    [disease_idx]
                )[0]

                species_conf = float(species_probs[species_idx])
                disease_conf = float(disease_probs[disease_idx])

            st.divider()

            st.header("📊 Hasil Analisis")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "🌱 Spesies Tanaman",
                    format_label(species_name)
                )

                st.metric(
                    "Species Confidence",
                    f"{species_conf * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "🦠 Kondisi Penyakit",
                    format_label(disease_name)
                )

                st.metric(
                    "Disease Confidence",
                    f"{disease_conf * 100:.2f}%"
                )

            st.divider()

            st.subheader("📌 Status Deteksi")

            if species_conf < THRESHOLD or disease_conf < THRESHOLD:

                st.warning(
                    "⚠️ Confidence rendah! Hasil prediksi perlu diperiksa kembali."
                )

            else:

                st.success(
                    "✅ Kedua prediksi memenuhi threshold confidence 70%."
                )

            # Additional disease information
            disease_info = DISEASE_INFO.get(
                str(disease_name)
            )

            if disease_info:

                st.divider()

                st.subheader("💡 Informasi Penyakit")

                st.write(
                    f"**{disease_info['name']}**"
                )

                st.write(
                    disease_info["symptoms"]
                )

                st.info(
                    f"Penanganan: {disease_info['treatment']}"
                )

            st.caption(
                "Catatan: Confidence rendah merupakan indikator ketidakpastian, "
                "bukan deteksi pasti bahwa gambar berasal dari luar dataset."
            )

    else:

        st.info(
            "Silakan upload gambar daun terlebih dahulu untuk memulai deteksi."
        )

    st.divider()

    st.caption(
        "PlantVision AI | Multi-Output CNN | 14 Species | 21 Disease Classes"
    )
