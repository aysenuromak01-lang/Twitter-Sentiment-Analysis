
import streamlit as st
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re

# NLTK kaynaklarını arka planda indir
@st.cache_resource
def download_resources():
    nltk.download('vader_lexicon')

download_resources()
sia = SentimentIntensityAnalyzer()

# Metin temizleme fonksiyonu (Gereksiz link, hashtag işareti ve durak kelimeleri temizler)
def clean_text(text):
    text = re.sub(r'http\S+', '', text) # Linkleri kaldır
    text = re.sub(r'[^a-zA-Z#\s]', '', text) # Sayı ve noktalama işaretlerini kaldır
    text = text.lower() # Küçük harfe çevir
    
    # Basit İngilizce gereksiz kelimeler (Stop Words) listesi
    stop_words = {"the", "is", "at", "which", "on", "and", "a", "an", "to", "in", "of", "for", "with", "this", "that", "it"}
    words = text.split()
    cleaned_words = [w for w in words if w not in stop_words]
    return " ".join(cleaned_words)

st.title("💉 Pfizer Aşısı Tweet Duygu Analizi & Kelime Bulutu")
st.write("Sosyal medya metinlerini temizleyin, duygu durumunu inceleyin ve trend kelimeleri görselleştirin.")

tab1, tab2 = st.tabs(["✍️ Anlık Metin Analizi", "📊 Twitter Veri Seti & Trend Kelime Bulutu"])

with tab1:
    st.subheader("Kendi Metninizi Test Edin")
    user_text = st.text_area("Analiz etmek istediğiniz İngilizce metni yazın:", 
                             value="The Pfizer vaccine is absolutely amazing and showing great results!")
    
    if st.button("Duygu Durumunu Analiz Et"):
        if user_text.strip() != "":
            cleaned = clean_text(user_text)
            scores = sia.polarity_scores(cleaned)
            compound = scores['compound']
            
            st.write(f"**Temizlenmiş Metin:** {cleaned}")
            
            if compound >= 0.05:
                st.success(f"😊 **Olumlu (Positive)** | Skor: {compound:.2f}")
            elif compound <= -0.05:
                st.error(f"😡 **Olumsuz (Negative)** | Skor: {compound:.2f}")
            else:
                st.info(f"😐 **Nötr (Neutral)** | Skor: {compound:.2f}")
        else:
            st.warning("Lütfen geçerli bir metin girin.")

with tab2:
    st.subheader("Trend Kelimeler ve Twitter Verisi")
    
    if st.button("Veriyi Yükle ve Analiz Et"):
        with st.spinner("Veri seti işleniyor ve Kelime Bulutu oluşturuluyor..."):
            try:
                df = pd.read_csv("vaccination_tweets.csv")

                
                # İlk 100 tweeti hızlı işlemek için örnekle ve temizle
                df_subset = df[['text']].head(100).dropna()
                df_subset['Temiz Metin'] = df_subset['text'].apply(clean_text)
                
                # Tüm temizlenmiş metinleri tek bir havuzda birleştir
                all_words = " ".join(df_subset['Temiz Metin'])
                
                # 1. Kelime Bulutu (Word Cloud) Oluşturma ve Çizdirme
                wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=50).generate(all_words)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                
                # Kelime bulutunu ekrana bas
                st.subheader("🔥 En Çok Konuşulan Trend Kelimeler")
                st.pyplot(fig)
                
                # 2. Duygu analizi ve ilk 5 satırın gösterimi
                def calc_sentiment(t):
                    c = sia.polarity_scores(t)['compound']
                    return 'Positive' if c >= 0.05 else ('Negative' if c <= -0.05 else 'Neutral')
                
                df_subset['Duygu'] = df_subset['Temiz Metin'].apply(calc_sentiment)
                
                st.subheader("📋 Analiz Edilen Örnek Tweetler")
                st.dataframe(df_subset[['Temiz Metin', 'Duygu']].head(5), use_container_width=True)
                
            except Exception as e:
                st.error(f"Bir hata oluştu: {e}")
