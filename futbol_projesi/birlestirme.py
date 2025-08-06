import pandas as pd

# 1. Verileri yükle
df_maclar = pd.read_csv("maclar.csv")
df_oyuncular = pd.read_csv("oyuncular.csv")

# 2. İsim ve ülke bilgilerini temizle (küçük harf, boşluksuz)
df_maclar["player_clean"] = df_maclar["player"].str.strip().str.lower()
df_oyuncular["OyuncuAdi_clean"] = df_oyuncular["OyuncuAdi"].str.strip().str.lower()

df_maclar["country_clean"] = df_maclar["nationality"].str.strip().str.lower()
df_oyuncular["Ulke_clean"] = df_oyuncular["Ülke"].str.strip().str.lower()

# 3. Sadece gerekli sütunları seç (takım bilgisi olmadan)
df_oyuncular = df_oyuncular[["OyuncuAdi_clean", "Ulke_clean", "ATTH", "CRE", "DEF", "TAC", "TEC"]]

# 4. Oyuncu adı + ülke ile birleştir
merged_df = pd.merge(
    df_maclar,
    df_oyuncular,
    left_on=["player_clean", "country_clean"],
    right_on=["OyuncuAdi_clean", "Ulke_clean"],
    how="left"
)

# 5. Temizlik: Geçici sütunları sil
merged_df.drop(["player_clean", "country_clean", "OyuncuAdi_clean", "Ulke_clean"], axis=1, inplace=True)

# 6. Eşleşmeyen oyuncuları kontrol et
eksikler = merged_df[merged_df["ATTH"].isna()][["player", "nationality"]].drop_duplicates()
if not eksikler.empty:
    print("Eşleşmeyen oyuncular:\n", eksikler)

# 7. CSV'yi kaydet
merged_df.to_csv("maclar_ve_oyuncu_stats_SON.csv", index=False, encoding="utf-8-sig")

print("✅ Birleştirme tamamlandı! 'maclar_ve_oyuncu_stats_SON.csv' oluşturuldu.")