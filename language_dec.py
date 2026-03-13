import streamlit as st
import pickle
import re
import numpy as np

# Kaydedilmiş dosyaları yükle
@st.cache_resource
def load_files():
    with open('language_detection_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('count_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, vectorizer, le

# Metin temizleme
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]|\d|\n|\r', '', text)
    return text

# Ana uygulama
def main():
    st.title("🌐 Dil Tespiti")
    
    try:
        model, vectorizer, le = load_files()
        
        text = st.text_area("Metin girin:", height=100)
        
        if st.button("Tespit Et") and text:
            cleaned = clean_text(text)
            X = vectorizer.transform([cleaned])
            pred = model.predict(X)[0]
            proba = np.max(model.predict_proba(X)) * 100
            
            dil = le.inverse_transform([pred])[0]
            st.success(f"**Dil:** {dil}  |  **Güven:** %{proba:.1f}")
            
    except FileNotFoundError:
        st.error("Model dosyaları bulunamadı!")

if __name__ == "__main__":
    main()