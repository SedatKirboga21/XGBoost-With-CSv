import pandas as pd

input_path = 'oyuncular.csv'  # dosya yolun
output_path = 'oyuncular_duzenli.csv'

with open(input_path, 'r', encoding='utf-8-sig') as f:
    lines = [line.strip() for line in f if line.strip()]  # boş satırları çıkar, satırları oku

data = []
header = ['Takım', 'FormaNumarası', 'OyuncuAdi', 'Mevki', 'Ülke', 'Yaş', 'ATTH', 'CRE', 'DEF', 'TAC', 'TEC']

# İlk satır header olabilir, ona göre başla
start_idx = 1 if lines[0].startswith('Tak') else 0

for i in range(start_idx, len(lines), 4):
    try:
        satir1 = lines[i]     # Örnek: Barcelona,9
        satir2 = lines[i+1]   # Oyuncu adı
        satir3 = lines[i+2]   # Mevki (örn. F, M, D)
        satir4 = lines[i+3]   # Ülke, yaş, atak, yaratıcılık, defans, taktik, teknik

        # 1. satırda takım ve forma numarasını ayır
        if ',' in satir1:
            takim, forma = satir1.split(',', 1)
        else:
            takim, forma = satir1, ''

        # 4. satırı virgüllerden ayır
        d_4 = satir4.split(',')

        ulke = d_4[0] if len(d_4) > 0 else ''
        yas = d_4[1] if len(d_4) > 1 else ''

        # Geri kalan istatistikler: atak, yaratıcılık, defans, taktik, teknik
        stats = d_4[2:] if len(d_4) > 2 else []

        # Eksik veri varsa doldur
        while len(stats) < 5:
            stats.append('')

        # Yaş kısmından "yrs" ve " " sil, sadece sayı kalacak şekilde temizle
        yas_num = yas.replace('yrs', '').replace('yr', '').strip()
        try:
            yas_num = int(yas_num)
        except:
            yas_num = ''

        # İstatistikleri float yap, boşsa ''
        stats_float = []
        for val in stats:
            try:
                stats_float.append(float(val))
            except:
                stats_float.append('')

        row = [takim.strip(), forma.strip(), satir2.strip(), satir3.strip(), ulke.strip(), yas_num] + stats_float

        data.append(row)
    except Exception as e:
        print(f"Hata satır {i} civarında: {e}")

# DataFrame oluştur
df = pd.DataFrame(data, columns=header)

# Sonucu CSV olarak kaydet
df.to_csv(output_path, index=False, encoding='utf-8-sig')

print(df.head())
