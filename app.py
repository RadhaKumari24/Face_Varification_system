import streamlit as st
from deepface import DeepFace
import os
import tempfile

st.set_page_config(page_title="Face Verification System", layout="wide")
st.title("👤 High-Accuracy Face Verification System")
st.write("Ek insaan ki 8-10 clear images upload karein aur phir 11vi image se test karein.")

if 'train_paths' not in st.session_state:
    st.session_state.train_paths = []
if 'temp_dir' not in st.session_state:
    st.session_state.temp_dir = tempfile.mkdtemp()

col1, col2 = st.columns(2)

# --- LEFT COLUMN: TRAINING ---
with col1:
    st.header("1. Training Data (8-10 Images)")
    uploaded_train_files = st.file_uploader(
        "Us insaan ki 8 se 10 clear photos select karein", 
        type=['jpg', 'jpeg', 'png'], 
        accept_multiple_files=True
    )
    
    if st.button("Model Train Karein", type="primary"):
        if len(uploaded_train_files) < 1:
            st.warning("Kripya pehle images upload karein!")
        else:
            st.session_state.train_paths = []
            for idx, file in enumerate(uploaded_train_files):
                path = os.path.join(st.session_state.temp_dir, f"train_{idx}_{file.name}")
                with open(path, "wb") as f:
                    f.write(file.getbuffer())
                st.session_state.train_paths.append(path)
            st.success(f"✅ {len(st.session_state.train_paths)} images ready hain!")
            
    if st.session_state.train_paths:
        cols = st.columns(4)
        for i, path in enumerate(st.session_state.train_paths):
            cols[i % 4].image(path, use_container_width=True)

# --- RIGHT COLUMN: TESTING ---
with col2:
    st.header("2. Testing (11th Image)")
    test_file = st.file_uploader(
        "Check karne ke liye 11vi photo upload karein", 
        type=['jpg', 'jpeg', 'png']
    )
    
    if test_file is not None:
        st.image(test_file, caption="Test Image", width=250)
        
        if st.button("Verify Karein (Check Match)", type="primary"):
            if not st.session_state.train_paths:
                st.error("⚠️ Pehle Left side mein Training images upload karke 'Model Train Karein' dabayein!")
            else:
                with st.spinner("ArcFace model se deep scanning ho rahi hai..."):
                    test_path = os.path.join(st.session_state.temp_dir, f"test_{test_file.name}")
                    with open(test_path, "wb") as f:
                        f.write(test_file.getbuffer())
                    
                    matches = 0
                    distances = []
                    
                    for train_img_path in st.session_state.train_paths:
                        try:
                            # ArcFace aur RetinaFace sabse accurate combination hai
                            result = DeepFace.verify(
                                img1_path=train_img_path, 
                                img2_path=test_path, 
                                model_name="ArcFace",
                                detector_backend="opencv",
                                distance_metric="cosine",
                                enforce_detection=True
                            )
                            distances.append(result["distance"])
                            if result["verified"]:
                                matches += 1
                        except Exception as e:
                            # Agar kisi photo mein chehra saaf nahi dikha toh use skip karein
                            pass
                    
                    if len(distances) == 0:
                        st.error("❌ Test image mein koi chehra (face) detect nahi ho paya! Kripya doosri clear photo lagayein.")
                    else:
                        best_distance = min(distances) # Sabse kam distance = sabse best match
                        
                        st.subheader("Result:")
                        # Agar kam se kam 2 photos se match ho YA best distance bahut kam (< 0.55) ho
                        if matches >= 2 or best_distance < 0.55:
                            confidence = max(0, min(100, (1 - best_distance) * 100))
                            st.success(f"🎉 **MATCH FOUND!** Ye image USI insaan ki hai! ({matches}/{len(distances)} photos se match hua | Confidence: {confidence:.1f}%)")
                        else:
                            st.error(f"❌ **NO MATCH!** Ye image us insaan ki NAHI hai. (Sirf {matches}/{len(distances)} photos se match hua)")
