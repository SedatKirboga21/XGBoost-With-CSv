import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from collections import Counter
import joblib
import tkinter as tk
from tkinter import scrolledtext
from datetime import datetime
import unicodedata
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageTk
import io
import base64
from sklearn.model_selection import GridSearchCV



def normalize_name(name):
    if isinstance(name, (list, np.ndarray)):
        return [normalize_name(n) for n in name]
    if pd.isna(name):
        return ''
    return unicodedata.normalize('NFKD', str(name)).encode('ASCII', 'ignore').decode('utf-8').lower().strip()


OFFENSIVE_POSITIONS = ['F', 'FW', 'CF', 'ST', 'M', 'CM', 'AM', 'DM', 'RM', 'LM']

# Lig katsayıları (Premier Lig = 1.0 referans alınarak)
LEAGUE_COEFFICIENTS = {
    'Premier League': 1.0,
    'La Liga': 0.95,
    'Bundesliga': 0.90,
    'Serie A': 0.90,
    'Ligue 1': 0.90,
    'other': 0.80  # Diğer ligler için varsayılan değer
}

LINEUP_OPTIONS = {
    '1': (4, 4, 2),
    '2': (4, 3, 3),
    '3': (4, 5, 1),
    '4': (3, 5, 2),
    '5': (3, 4, 3)
}


def load_data(filepath):
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    df["team"] = df["team"].apply(normalize_name)
    df["opponent"] = df["opponent"].apply(normalize_name)
    df["player"] = df["player"].apply(normalize_name)
    df[['home_score', 'away_score']] = df['score'].str.split(' - ', expand=True).astype(int)
    df['team_score'] = np.where(df['location'] == 'home', df['home_score'], df['away_score'])
    df = df.reset_index()
    df.fillna(0, inplace=True)
    return df


def get_team_attack_defense_stats(df_kadro, df_maclar, team_name):
    team_name = normalize_name(team_name)

    # --- HESAPLAMA İÇİN SADECE İLGİLİ TAKIMIN MAÇLARINI AL ---
    team_matches = df_maclar[df_maclar['team'] == team_name].copy()

    # Maç verisi yoksa temel değerlerle dön
    if team_matches.empty:
        # Kadro verisinden temel güçleri al
        team_kadro = df_kadro[df_kadro['Takım'] == team_name].copy()
        base_atk = team_kadro[team_kadro['Mevki'].isin(['F', 'FW', 'ST'])][
            'ATTH'].mean() if not team_kadro.empty else 65
        base_def = team_kadro[team_kadro['Mevki'].isin(['D', 'CB', 'RB', 'LB'])][
            'DEF'].mean() if not team_kadro.empty else 65
        return {
            'atk_avg': max(0, min(100, base_atk)),
            'def_avg': max(0, min(100, base_def)),
            'league': 'other', 'league_coeff': LEAGUE_COEFFICIENTS['other']
        }

    # --- LİG BİLGİSİ VE KADRO GÜCÜ ---
    league = team_matches['league'].iloc[0]
    league_coeff = LEAGUE_COEFFICIENTS.get(league, LEAGUE_COEFFICIENTS['other'])

    team_kadro = df_kadro[df_kadro['Takım'] == team_name].copy()
    base_atk = pd.to_numeric(team_kadro[team_kadro['Mevki'].isin(['F', 'FW', 'ST'])]['ATTH'], errors='coerce').mean()
    base_def = pd.to_numeric(team_kadro[team_kadro['Mevki'].isin(['D', 'CB', 'RB', 'LB'])]['DEF'],
                             errors='coerce').mean()
    base_atk = base_atk if pd.notna(base_atk) else 65
    base_def = base_def if pd.notna(base_def) else 65

    # --- YENİLİK: SADECE SON 5 MAÇIN PERFORMANSINI AL (FORM DURUMU) ---
    team_matches.sort_values('match_date', ascending=False, inplace=True)
    recent_matches = team_matches.head(5)  # Form için son 5 maçı al

    # Maç kimliği ve performans metrikleri
    match_identifier = ['match_date', 'opponent']
    match_totals = recent_matches.groupby(match_identifier)[
        ['xg', 'shots', 'shots_on_target', 'blocks', 'interceptions', 'tackles']].sum()

    avg_match_performance = match_totals.mean().to_dict()

    # ATAK ve DEFANS HESAPLAMALARI AYNI KALIYOR, SADECE DAHA GÜNCEL VERİ KULLANIYORUZ
    atk_performance_bonus = (
            avg_match_performance.get('xg', 0) * 4.0 +  # 3.0'dan 4.0'a
            avg_match_performance.get('shots', 0) * 0.3 +  # 0.2'den 0.3'e
            avg_match_performance.get('shots_on_target', 0) * 0.5  # 0.4'ten 0.5'e
    )
    combined_atk = base_atk + (atk_performance_bonus * league_coeff)

    def_performance_bonus = (
            avg_match_performance.get('blocks', 0) * 0.25 +
            avg_match_performance.get('interceptions', 0) * 0.15 +
            avg_match_performance.get('tackles', 0) * 0.10
    )
    combined_def = base_def + (def_performance_bonus * league_coeff)

    return {
        'atk_avg': max(0, min(100, combined_atk)),
        'def_avg': max(0, min(100, combined_def)),
        'league': league,
        'league_coeff': league_coeff
    }


# Lütfen projenizdeki train_models fonksiyonunu bu blokla tamamen değiştirin.
def train_models(df_maclar, df_kadro):
    # --- ADIM 1: ÖZELLİK MÜHENDİSLİĞİ (FORM HESAPLAMA) ---
    print("Özellik mühendisliği başlıyor: Form özellikleri hesaplanıyor...")

    # 1.1. Veriyi kronolojik olarak sırala (hareketli ortalamalar için şart)
    df_maclar.sort_values(by=['player', 'match_date'], inplace=True)

    # 1.2. Oyuncu Formu: Her oyuncunun geçmiş 3 maçtaki performans ortalamaları
    # .shift(1) gelecekteki veriyi sızdırmamızı engeller (çok önemli!)
    player_rolling_stats = df_maclar.groupby('player')[['xg', 'shots', 'assists']].rolling(window=3,
                                                                                           min_periods=1).mean().shift(
        1)
    player_rolling_stats.rename(columns={
        'xg': 'player_form_xg_last_3',
        'shots': 'player_form_shots_last_3',
        'assists': 'player_form_assists_last_3'
    }, inplace=True)

    # 1.3. Takım Formu: Takımın geçmiş 3 maçtaki gol ortalaması
    df_maclar.sort_values(by=['team', 'match_date'], inplace=True)
    team_rolling_stats = df_maclar.groupby('team')[['team_score']].rolling(window=3, min_periods=1).mean().shift(1)
    team_rolling_stats.rename(columns={'team_score': 'team_form_goals_last_3'}, inplace=True)

    # 1.4. Form verilerini ana veri setine ekle
    df_maclar = pd.concat([df_maclar.reset_index(drop=True),
                           player_rolling_stats.reset_index(drop=True),
                           team_rolling_stats.reset_index(drop=True)], axis=1)

    df_maclar.fillna(0, inplace=True)
    print("Özellik mühendisliği tamamlandı.")

    # --- VERİ HAZIRLAMA ---
    goal_data = df_maclar[df_maclar['position'].isin(OFFENSIVE_POSITIONS) &
                          (df_maclar['minutes'] > 10)].copy()

    goal_data['opp_def_kadro_avg'] = goal_data['opponent'].apply(
        lambda opp: get_team_attack_defense_stats(df_kadro, df_maclar, opp)['def_avg']
    )

    # YENİ "FORM" ÖZELLİKLERİNİ MODELİN KULLANACAĞI LİSTEYE EKLE
    features_to_keep = [
        'team', 'location', 'opponent', 'nationality', 'position',
        'xg', 'shots', 'shots_on_target', 'xg_assist', 'passes_completed',
        'passes', 'passes_pct', 'progressive_passes', 'carries',
        'progressive_carries', 'take_ons', 'take_ons_won', 'minutes',
        'opp_def_kadro_avg', 'tackles', 'interceptions', 'blocks',
        # --- YENİ EKLENEN AKILLI ÖZELLİKLER ---
        'player_form_xg_last_3',
        'player_form_shots_last_3',
        'player_form_assists_last_3',
        'team_form_goals_last_3'
    ]

    cat_cols = ['team', 'location', 'opponent', 'nationality', 'position']
    num_cols = [col for col in features_to_keep if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ], remainder='passthrough')

    X = goal_data[features_to_keep]
    y = goal_data[['goals', 'assists']]
    X_transformed = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

    # --- ADIM 2: EN İYİ PARAMETRELERLE MODELİ EĞİTME ---

    # GridSearchCV ile bulduğunuz en iyi parametreleri buraya giriyoruz.
    print("Optimize edilmiş parametrelerle model eğitiliyor...")
    best_params = {
        'objective': 'reg:squarederror',
        'random_state': 42,
        'n_estimators': 150,
        'max_depth': 4,
        'learning_rate': 0.03,
        'subsample': 0.9,
        'colsample_bytree': 0.8  # Bu parametre GridSearch'te yoktu, orijinalden alabiliriz.
    }

    # Modeli doğrudan bu en iyi parametrelerle eğitiyoruz.
    model = MultiOutputRegressor(XGBRegressor(**best_params))
    model.fit(X_train, y_train)
    print("Model eğitimi tamamlandı.")

    # Model değerlendirme
    y_pred = model.predict(X_test)
    print("\n🎯 FORM ÖZELLİKLERİ + OPTİMİZE EDİLMİŞ MODEL PERFORMANSI")
    print("MAE (goller):", mean_absolute_error(y_test['goals'], y_pred[:, 0]))
    print("MAE (asistler):", mean_absolute_error(y_test['assists'], y_pred[:, 1]))
    print("R² (goller):", r2_score(y_test['goals'], y_pred[:, 0]))
    print("R² (asistler):", r2_score(y_test['assists'], y_pred[:, 1]))

    # --- ADIM 3: ÖZELLİK ÖNEMİNİ GÖRSELLEŞTİRME ---
    print("Özellik önemi grafiği oluşturuluyor...")
    try:
        feature_names = preprocessor.get_feature_names_out()
        importances_goal = model.estimators_[0].feature_importances_
        forest_importances_goal = pd.Series(importances_goal, index=feature_names).sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(10, 12))
        forest_importances_goal.head(30).plot.barh(ax=ax)
        ax.set_title("Gol Tahmini için En Önemli Özellikler")
        ax.invert_yaxis()  # En önemli olan en üstte olsun
        fig.tight_layout()
        plt.show()
    except Exception as e:
        print(f"Grafik çizilirken bir hata oluştu: {e}")

    return model, preprocessor, features_to_keep


def get_player_input(df_maclar, df_kadro, player, team, opponent, location, features):
    player = normalize_name(player)
    team = normalize_name(team)
    opponent = normalize_name(opponent)

    player_matches = df_maclar[(df_maclar['player'] == player) & (df_maclar['minutes'] > 10)].sort_values('match_date',
                                                                                                          ascending=False)
    team_matches = df_maclar[(df_maclar['team'] == team)].sort_values('match_date',
                                                                      ascending=False)  # dakika>10 şartı kaldırıldı

    if player_matches.empty:
        return None

    player_form_last_3 = player_matches.head(3)
    player_form_xg = player_form_last_3['xg'].mean()
    player_form_shots = player_form_last_3['shots'].mean()
    player_form_assists = player_form_last_3['assists'].mean()

    team_form_goals = team_matches.head(3)['team_score'].mean()

    # NaN kontrolü
    player_form_xg = player_form_xg if pd.notna(player_form_xg) else 0
    player_form_shots = player_form_shots if pd.notna(player_form_shots) else 0
    player_form_assists = player_form_assists if pd.notna(player_form_assists) else 0
    team_form_goals = team_form_goals if pd.notna(team_form_goals) else 0

    base_numeric_features = [f for f in features if f not in
                             ['team', 'location', 'opponent', 'nationality', 'position',
                              'player_form_xg_last_3', 'player_form_shots_last_3',
                              'player_form_assists_last_3', 'team_form_goals_last_3',
                              'opp_def_kadro_avg']]

    means = player_matches[base_numeric_features].mean()

    last_row = player_matches.iloc[0]

    opponent_stats = get_team_attack_defense_stats(df_kadro, df_maclar, opponent)
    opp_def_avg_for_match = opponent_stats['def_avg']

    input_data = {
        **means.to_dict(),
        'team': team,
        'location': location,
        'opponent': opponent,
        'nationality': last_row['nationality'],
        'position': last_row['position'],
        'opp_def_kadro_avg': opp_def_avg_for_match,
        'player_form_xg_last_3': player_form_xg,
        'player_form_shots_last_3': player_form_shots,
        'player_form_assists_last_3': player_form_assists,
        'team_form_goals_last_3': team_form_goals
    }

    return pd.DataFrame([input_data], columns=features)


def predict_player(player, team, opponent, location, df_maclar, df_kadro, model, preprocessor, features):
    original_name = player
    player_norm = normalize_name(player)

    # get_player_input zaten doğru formatta bir DataFrame döndürüyor
    data = get_player_input(df_maclar, df_kadro, player_norm, team, opponent, location, features)

    if data is None:
        # Oyuncu için veri bulunamazsa konsola yazdırmak yerine sessizce 0 döndür
        return 0, 0

    # Oyuncunun pozisyonu hücumcu değilse tahmin yapma
    if data['position'].iloc[0] not in OFFENSIVE_POSITIONS:
        return 0, 0

    # Veriyi dönüştür ve tahmini yap
    X = preprocessor.transform(data)
    pred = model.predict(X)[0]

    # Negatif değerleri önle
    xg = max(0, pred[0])
    assist = max(0, pred[1])

    # Konsola yazdırma işlemini ana simülasyon döngüsüne bırakmak daha iyi olabilir.
    # print(f"{original_name} → xG: {xg:.2f}, Asist: {assist:.2f}")
    return xg, assist


def select_lineup(df_kadro, team):
    team = normalize_name(team)
    df_kadro["OyuncuAdi"] = df_kadro["OyuncuAdi"].apply(normalize_name)
    team_kadro = df_kadro[df_kadro['Takım'] == team].copy()

    print(f"\n📌 {team.upper()} için diziliş seçin:")
    for k, v in LINEUP_OPTIONS.items():
        print(f"  {k}. {v[0]}-{v[1]}-{v[2]}")
    fkey = input("Seçiminiz (1-5): ").strip()
    if fkey not in LINEUP_OPTIONS:
        print("Geçersiz diziliş. 4-3-3 seçildi.")
        fkey = '2'
    df_count, mf_count, fw_count = LINEUP_OPTIONS[fkey]
    selected = []

    def pick_players(pos_label, count):
        candidates = team_kadro[team_kadro['Mevki'] == pos_label]['OyuncuAdi'].unique().tolist()
        if not candidates:
            print(f"{pos_label} pozisyonunda oyuncu bulunamadı.")
            return []

        print(f"\n🔹 {pos_label} için {count} oyuncu seçin:")
        for i in range(0, len(candidates), 3):
            row = ''
            for j in range(3):
                idx = i + j
                if idx < len(candidates):
                    player_name = candidates[idx]
                    row += f"{str(idx + 1).rjust(2)}. {player_name:<25}"
            print(row)

        valid_picks = []
        while len(valid_picks) < count:
            picks = input(f"Seçimler (virgülle ayır): ").split(',')
            for i in picks:
                i = i.strip()
                if i.isdigit():
                    ix = int(i) - 1
                    if 0 <= ix < len(candidates):
                        player_name = candidates[ix]
                        if player_name not in valid_picks:
                            valid_picks.append(player_name)
                if len(valid_picks) == count:
                    break
            if len(valid_picks) < count:
                print(f"❗ {count} oyuncu seçmelisiniz. Tekrar deneyin.")
                valid_picks.clear()

        return valid_picks

    gk = pick_players('G', 1)
    defenders = pick_players('D', df_count)
    midfielders = pick_players('M', mf_count)
    forwards = pick_players('F', fw_count)

    selected = gk + defenders + midfielders + forwards
    return selected, (df_count, mf_count, fw_count)


def format_lineup_display(lineup, formation):
    df_count, mf_count, fw_count = formation
    gk = lineup[0]
    defenders = lineup[1:1 + df_count]
    midfielders = lineup[1 + df_count:1 + df_count + mf_count]
    forwards = lineup[1 + df_count + mf_count:]

    lines = []
    lines.append(f"       [G] {gk}")
    lines.append("[D] " + "    ".join(defenders))
    lines.append("[M] " + "    ".join(midfielders))
    lines.append("[F] " + "    ".join(forwards))
    return "\n".join(lines)


def predict_team_score_by_xg(team_name, opponent_name, location, df_maclar, df_kadro, lineup, verbose=True):
    team_name = normalize_name(team_name)
    opponent_name = normalize_name(opponent_name)

    # Takım istatistikleri
    team_stats = get_team_attack_defense_stats(df_kadro, df_maclar, team_name)
    opponent_stats = get_team_attack_defense_stats(df_kadro, df_maclar, opponent_name)

    # Takımın ortalama xG'sini al
    team_xg_series = df_maclar[df_maclar['team'] == team_name]['xg_team']
    team_avg_xg = team_xg_series.mean() if not team_xg_series.empty else 1.3

    # Temel beklentiyi takımın ortalama xG'si ve lig gücüyle başlat
    base_lam = team_avg_xg * team_stats['league_coeff']

    # --- TEK VE KRİTİK DEĞİŞİKLİK BURADA ---
    # Güç farkının etkisini artırmak için bölme faktörünü 75'ten 35'e düşürüyoruz.
    # Bu, aynı reyting farkının gol sayısı üzerinde daha büyük bir etki yaratmasını sağlar.
    strength_modifier = (team_stats['atk_avg'] - opponent_stats['def_avg']) / 35.0

    # Ev sahibi takıma standart bir gol avantajı ekle
    home_advantage = 0.20 if location == 'home' else 0

    # Tüm bileşenleri toplayarak final lambda'yı hesapla
    lam = base_lam + strength_modifier + home_advantage

    # Lambda'nın çok düşmesini engellemek için bir taban değer (örn: 0.2) belirle
    lam = max(0.2, lam)

    if verbose:
        # Detaylı çıktıları bu fonksiyonun içinden kaldırmak kafa karışıklığını azaltabilir.
        # İsterseniz bu bloğu yorum satırı yapabilirsiniz.
        print(f"\n⚽ {team_name} skor modeli:")
        print(f"   Temel Beklenti (xG * Lig): {base_lam:.2f}")
        print(f"   Güç Farkı Modifiyesi: {strength_modifier:.2f}")
        print(f"   Ev Sahibi Avantajı: {home_advantage:.2f}")
        print(f"   → Final Beklenen Gol (λ): {lam:.2f}")

    return np.random.poisson(lam)

def save_all(model, preprocessor, features):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(model, f"goal_model_{ts}.joblib")
    joblib.dump(preprocessor, f"preprocessor_{ts}.joblib")
    joblib.dump(features, f"features_{ts}.joblib")


def generate_match_report(home_team, away_team, home_stats, away_stats,
                          home_scores, away_scores, score_combinations):
    # Create figure with simplified layout
    plt.style.use('ggplot')
    fig = plt.figure(figsize=(24, 24), facecolor='#f5f5f5')
    gs = GridSpec(4, 2, figure=fig, height_ratios=[0.5, 1, 1, 1.5])

    # Match header
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis('off')
    ax_header.text(0.5, 0.7, f"{home_team.upper()} vs {away_team.upper()}",
                   fontsize=42, ha='center', va='center', fontweight='bold', color='#333333')
    ax_header.text(0.5, 0.3, "MATCH PREDICTION REPORT",
                   fontsize=30, ha='center', va='center', style='italic', color='#555555')

    # Team strengths
    ax_strengths = fig.add_subplot(gs[1, :])
    ax_strengths.axis('off')

    strength_data = [
        ["", home_team, away_team],
        ["⚽ ATTACK", f"{home_stats['atk_avg']:.1f}", f"{away_stats['atk_avg']:.1f}"],
        ["🛡 DEFENSE", f"{home_stats['def_avg']:.1f}", f"{away_stats['def_avg']:.1f}"],
        ["🏆 LEAGUE", f"{home_stats['league']} ({home_stats['league_coeff']:.2f})",
         f"{away_stats['league']} ({away_stats['league_coeff']:.2f})"],
        ["⭐ OVERALL", f"{(home_stats['atk_avg'] + home_stats['def_avg']) / 2:.1f}",
         f"{(away_stats['atk_avg'] + away_stats['def_avg']) / 2:.1f}"]
    ]

    strength_table = ax_strengths.table(cellText=strength_data,
                                        loc='center',
                                        cellLoc='center',
                                        colWidths=[0.3, 0.35, 0.35])
    strength_table.auto_set_font_size(False)
    strength_table.set_fontsize(20)
    strength_table.scale(1, 3)
    for (i, j), cell in strength_table.get_celld().items():
        if i == 0:
            cell.set_text_props(fontweight='bold', color='white')
            cell.set_facecolor('#333333')
    ax_strengths.set_title('TEAM STRENGTHS COMPARISON', fontsize=28, pad=30, fontweight='bold')

    # Simulation results
    ax_sim_results = fig.add_subplot(gs[2, 0])
    score_probs = [
        [f"{home_team} WINS", f"{100 * sum(h > a for h, a in zip(home_scores, away_scores)) / len(home_scores):.1f}%"],
        [f"{away_team} WINS", f"{100 * sum(a > h for h, a in zip(home_scores, away_scores)) / len(home_scores):.1f}%"],
        ["DRAW", f"{100 * sum(h == a for h, a in zip(home_scores, away_scores)) / len(home_scores):.1f}%"]
    ]

    ax_sim_results.axis('off')
    sim_table = ax_sim_results.table(cellText=score_probs,
                                     loc='center',
                                     cellLoc='center')
    sim_table.auto_set_font_size(False)
    sim_table.set_fontsize(20)
    sim_table.scale(1, 3)
    ax_sim_results.set_title('WIN PROBABILITY', fontsize=24, pad=30, fontweight='bold')

    # Score distribution
    ax_score_dist = fig.add_subplot(gs[2, 1])
    top_scores = score_combinations.most_common(5)
    scores = [f"{h}-{a}" for (h, a), _ in top_scores]
    probs = [100 * c / len(home_scores) for _, c in top_scores]

    bars = ax_score_dist.barh(scores, probs, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax_score_dist.bar_label(bars, fmt='%.1f%%', padding=5, fontsize=18)
    ax_score_dist.set_xlabel('Probability (%)', fontsize=20)
    ax_score_dist.tick_params(axis='both', labelsize=18)
    ax_score_dist.set_title('MOST PROBABLE SCORES', fontsize=24, pad=20, fontweight='bold')
    ax_score_dist.grid(True, linestyle='--', alpha=0.7)

    # Goal Distribution
    ax_goal_dist = fig.add_subplot(gs[3, :])
    bins = np.arange(0, max(max(home_scores), max(away_scores)) + 1.5)

    ax_goal_dist.hist([home_scores, away_scores], bins=bins, label=[home_team, away_team],
                      color=['blue', 'red'], alpha=0.7, edgecolor='black')
    ax_goal_dist.set_xlabel('Goals Scored', fontsize=20)
    ax_goal_dist.set_ylabel('Frequency', fontsize=20)
    ax_goal_dist.set_title('GOAL DISTRIBUTION', fontsize=24, pad=20, fontweight='bold')
    ax_goal_dist.legend(fontsize=16)
    ax_goal_dist.grid(True, linestyle='--', alpha=0.7)
    ax_goal_dist.tick_params(axis='both', labelsize=18)

    plt.tight_layout(pad=5)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)

    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    return img_str


# Projenizdeki bu fonksiyonu aşağıdaki ile değiştirin.
def simulate_match_gui_terminal_input(df_maclar, df_kadro, model, preprocessor, features):
    # Initialize output
    output_lines = []

    # Team selection
    teams_df = df_maclar[['team', 'league']].drop_duplicates().dropna()
    teams_df['team'] = teams_df['team'].apply(normalize_name)
    league_team_map = {l: sorted(teams_df[teams_df['league'] == l]['team'].tolist())
                       for l in teams_df['league'].unique()}

    team_map = {}
    idx = 1
    print("\n📋 Teams:")

    # --- DEĞİŞİKLİK BAŞLANGICI: LİG SIRASINI SABİTLEME ---

    # İstediğimiz sıralamayı bir liste olarak tanımlıyoruz.
    DESIRED_LEAGUE_ORDER = ['Premier League', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1']

    # Döngüyü .unique() yerine bu sabit listeye göre kuruyoruz.
    for league in DESIRED_LEAGUE_ORDER:
        # Eğer veri setinde o lig varsa, yazdır.
        if league in league_team_map:
            print(f"\n🏆 {league}:")
            teams = league_team_map[league]
            for i in range(0, len(teams), 6):
                line = ''
                for team in teams[i:i + 6]:
                    team_map[str(idx)] = team
                    line += f"{str(idx).rjust(2)}. {team:<18} "
                    idx += 1
                print(line.strip())

    # --- DEĞİŞİKLİK SONU ---

    # Get user input
    h = input("\nHome team number: ").strip()
    a = input("Away team number: ").strip()

    if h not in team_map or a not in team_map:
        # Bu fonksiyonu kullanmadığınız için show_in_gui yerine print kullanıyorum.
        print("❌ Invalid team selection.")
        return

    home_team, away_team = team_map[h], team_map[a]

    # Fonksiyonun geri kalanı tamamen aynı, hiçbir değişiklik yok.
    # ... (lineup selection, simulation, report generation vb.)
    print(f"\n📌 {home_team.upper()} lineup selection:")
    home_lineup, home_form = select_lineup(df_kadro, home_team)
    print(f"\n📌 {away_team.upper()} lineup selection:")
    away_lineup, away_form = select_lineup(df_kadro, away_team)

    home_stats = get_team_attack_defense_stats(df_kadro, df_maclar, home_team)
    away_stats = get_team_attack_defense_stats(df_kadro, df_maclar, away_team)

    n_simulations = 1000
    home_scores = [predict_team_score_by_xg(home_team, away_team, 'home', df_maclar, df_kadro, home_lineup, False)
                   for _ in range(n_simulations)]
    away_scores = [predict_team_score_by_xg(away_team, home_team, 'away', df_maclar, df_kadro, away_lineup, False)
                   for _ in range(n_simulations)]

    score_combinations = Counter(zip(home_scores, away_scores))
    most_common = score_combinations.most_common(1)[0][0]
    home_wins = sum(h > a for h, a in zip(home_scores, away_scores))
    away_wins = sum(a > h for h, a in zip(home_scores, away_scores))
    draws = sum(h == a for h, a in zip(home_scores, away_scores))

    sim_img_str = generate_match_report(
        home_team=home_team,
        away_team=away_team,
        home_stats=home_stats,
        away_stats=away_stats,
        home_scores=home_scores,
        away_scores=away_scores,
        score_combinations=score_combinations
    )

    lineup_img_str = generate_lineup_report(
        home_team=home_team,
        away_team=away_team,
        home_lineup=home_lineup,
        away_lineup=away_lineup,
        home_form=home_form,
        away_form=away_form
    )

    sim_output = f"\n🏟 Simulation: {home_team} vs {away_team}\n"
    sim_output += f"{home_team} Attack: {home_stats['atk_avg']:.1f}, Defense: {home_stats['def_avg']:.1f}, League: {home_stats['league']} ({home_stats['league_coeff']})\n"
    sim_output += f"{away_team} Attack: {away_stats['atk_avg']:.1f}, Defense: {away_stats['def_avg']:.1f}, League: {away_stats['league']} ({away_stats['league_coeff']})\n\n"
    sim_output += f"📊 {n_simulations} Simulation Results:\n"
    sim_output += f"   {home_team} Avg Goals: {np.mean(home_scores):.2f}\n"
    sim_output += f"   {away_team} Avg Goals: {np.mean(away_scores):.2f}\n\n"
    sim_output += f"🏆 Match Outcome Probabilities:\n"
    sim_output += f"   {home_team} Win: {home_wins / n_simulations * 100:.1f}%\n"
    sim_output += f"   {away_team} Win: {away_wins / n_simulations * 100:.1f}%\n"
    sim_output += f"   Draw: {draws / n_simulations * 100:.1f}%\n\n"
    sim_output += f"🎯 Most Likely Score: {home_team} {most_common[0]} - {most_common[1]} {away_team}\n"

    lineup_output = "\n📋 PLAYER xG VALUES\n\n"
    lineup_output += f"🔵 {home_team.upper()}:\n"
    lineup_output += "\n".join([
        f"{player}: {predict_player(player, home_team, away_team, 'home', df_maclar, df_kadro, model, preprocessor, features)[0]:.2f} xG"
        for player in home_lineup
    ]) + "\n\n"

    lineup_output += f"🔴 {away_team.upper()}:\n"
    lineup_output += "\n".join([
        f"{player}: {predict_player(player, away_team, home_team, 'away', df_maclar, df_kadro, model, preprocessor, features)[0]:.2f} xG"
        for player in away_lineup
    ]) + "\n"

    show_in_gui_with_images(sim_output, sim_img_str, is_simulation=True)
    show_in_gui_with_images(lineup_output, lineup_img_str, is_simulation=False)


def generate_formation_positions(formation, is_home=True):
    df_count, mf_count, fw_count = formation
    positions = []

    # Goalkeeper position
    x = 1 if is_home else 99
    positions.append((x, 35))

    # Defenders - more spread out
    def_y = np.linspace(15, 55, df_count)
    x = 10 if is_home else 90
    for y in def_y:
        positions.append((x, y))

    # Midfielders - more space between lines
    mf_y = np.linspace(10, 60, mf_count)
    x = 30 if is_home else 70
    for y in mf_y:
        positions.append((x, y))

    # Forwards - higher up the pitch
    fw_y = np.linspace(20, 50, fw_count)
    x = 45 if is_home else 55
    for y in fw_y:
        positions.append((x, y))

    return positions


def show_in_gui_with_images(output_text, img_str=None, is_simulation=True):
    """Show output with graphical elements"""
    root = tk.Tk()
    root.title("Match Simulation Report" if is_simulation else "Team Lineup & Player xG Values")

    # Create main frame
    main_frame = tk.Frame(root)
    main_frame.pack(fill=tk.BOTH, expand=True)

    # Text output
    text_frame = tk.Frame(main_frame)
    text_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    text_area = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD,
                                          width=60 if is_simulation else 40,
                                          height=40,
                                          font=("Courier", 10))
    text_area.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
    text_area.insert(tk.END, output_text)
    text_area.config(state=tk.DISABLED)

    # Image display
    if img_str:
        img_frame = tk.Frame(main_frame)
        img_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        img_data = base64.b64decode(img_str)
        img = Image.open(io.BytesIO(img_data))
        img = img.resize((800, 600), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        img_label = tk.Label(img_frame, image=photo)
        img_label.image = photo
        img_label.pack(padx=10, pady=10)

    root.mainloop()


def show_in_gui(output_text):
    """Tüm çıktıyı GUI'de gösterir"""
    root = tk.Tk()
    root.title("Maç Simülasyonu Sonuçları")

    text_area = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=100, height=45, font=("Courier", 11))
    text_area.pack(padx=10, pady=10)
    text_area.insert(tk.END, output_text)
    text_area.config(state=tk.DISABLED)

    root.mainloop()


def generate_lineup_report(home_team, away_team, home_lineup, away_lineup,
                           home_form, away_form):
    plt.style.use('ggplot')
    fig = plt.figure(figsize=(16, 12), facecolor='#f5f5f5')
    ax = fig.add_subplot(111)
    ax.axis('off')

    # Football pitch background
    pitch = plt.Rectangle((0, 0), 100, 70, facecolor='#2e8b57', alpha=0.3)
    ax.add_patch(pitch)

    # Center line
    ax.plot([50, 50], [0, 70], 'w-', linewidth=1)

    # Home team formation
    home_positions = generate_formation_positions(home_form, is_home=True)
    for i, (x, y) in enumerate(home_positions):
        ax.plot(x, y, 'o', markersize=20, color='blue')
        ax.text(x, y - 3, home_lineup[i].split()[-1],
                ha='center', va='center', fontsize=12, color='white',
                bbox=dict(facecolor='blue', alpha=0.7, boxstyle='round'))

    # Away team formation
    away_positions = generate_formation_positions(away_form, is_home=False)
    for i, (x, y) in enumerate(away_positions):
        ax.plot(x, y, 'o', markersize=20, color='red')
        ax.text(x, y - 3, away_lineup[i].split()[-1],
                ha='center', va='center', fontsize=12, color='white',
                bbox=dict(facecolor='red', alpha=0.7, boxstyle='round'))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)

    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    return img_str


def main():
    global df_kadro
    df_maclar = load_data("maclar.csv")
    df_kadro = pd.read_csv("oyuncular.csv", encoding="utf-8-sig")
    df_kadro["Takım"] = df_kadro["Takım"].apply(normalize_name)
    df_kadro["OyuncuAdi"] = df_kadro["OyuncuAdi"].apply(normalize_name)

    model, preprocessor, features = train_models(df_maclar, df_kadro)
    save_all(model, preprocessor, features)
    simulate_match_gui_terminal_input(df_maclar, df_kadro, model, preprocessor, features)


if __name__ == '__main__':
    main()