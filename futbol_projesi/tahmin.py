import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBRegressor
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


def normalize_name(name):
    if isinstance(name, (list, np.ndarray)):
        return [normalize_name(n) for n in name]
    if pd.isna(name):
        return ''
    return unicodedata.normalize('NFKD', str(name)).encode('ASCII', 'ignore').decode('utf-8').lower().strip()

OFFENSIVE_POSITIONS = ['F', 'FW', 'CF', 'ST', 'M', 'CM', 'AM', 'DM', 'RM', 'LM']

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

    # Skor kolonundan takım ve rakip gol sayısını çıkar
    df[['team_score', 'opponent_score']] = df['score'].str.split('-', expand=True).astype(int)

    # goals_conceded kolonu ekle (opponent_score'dan)
    df['goals_conceded'] = df['opponent_score']
    df = df.reset_index()
    df.fillna(0, inplace=True)
    return df


def get_opponent_defense_averages(df):
    # Rakip takım bazında blok ve müdahale ortalaması
    return df.groupby('team')[['blocks', 'interceptions']].mean().add_prefix('opp_avg_')


def get_team_attack_defense_stats(df_kadro, team_name):
    team_name = normalize_name(team_name)
    # Atak ve defans gücünü sadece statları olan oyunculardan hesapla
    atk_df = df_kadro[(df_kadro['Takım'] == team_name) & (df_kadro['Mevki'].isin(['F']))].copy()
    def_df = df_kadro[(df_kadro['Takım'] == team_name) & (df_kadro['Mevki'].isin(['D']))].copy()

    atk_df['ATTH'] = pd.to_numeric(atk_df['ATTH'], errors='coerce')
    def_df['DEF'] = pd.to_numeric(def_df['DEF'], errors='coerce')

    atk_valid = atk_df.dropna(subset=['ATTH'])
    def_valid = def_df.dropna(subset=['DEF'])

    atk_avg = atk_valid['ATTH'].mean() if not atk_valid.empty else 0
    def_avg = def_valid['DEF'].mean() if not def_valid.empty else 0
    return atk_avg, None, None, def_avg, None, None


def get_opponent_def_avg_from_kadro(df_kadro, opponent_name):
    _, _, _, def_avg, _, _ = get_team_attack_defense_stats(df_kadro, normalize_name(opponent_name))
    return def_avg


def plot_feature_importance(model, preprocessor, feature_names, model_name):
    """Model özellik önem sıralamasını gösterir"""
    try:
        # Kategorik ve sayısal özellik isimlerini birleştir
        cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out().tolist()
        num_features = [f for f in feature_names if f not in preprocessor.named_transformers_['cat'].feature_names_in_]
        all_features = cat_features + num_features

        # Önem sıralamasını al
        importance = model.feature_importances_

        # DataFrame oluştur ve sırala
        feat_imp = pd.DataFrame({'Özellik': all_features, 'Önem': importance})
        feat_imp = feat_imp.sort_values('Önem', ascending=False)

        # Grafik oluştur
        plt.figure(figsize=(10, 8))
        feat_imp.head(20).plot.barh(x='Özellik', y='Önem')
        plt.title(f'{model_name} - Önemli Özellikler')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"Özellik önemi grafiği oluşturulamadı: {e}")


def train_goal_model(df, df_kadro):
    """Gol tahmini modelini eğitir (overfitting'e karşı optimize edilmiş)"""
    print("\n⚽ Gol Modeli Eğitiliyor...")

    # Veri hazırlama
    goal_data = df[df['position'].isin(OFFENSIVE_POSITIONS) & (df['minutes'] > 10)].copy()

    # Savunma istatistiklerini ekle
    defense_means = get_opponent_defense_averages(df)
    goal_data = goal_data.merge(defense_means, left_on='opponent', right_index=True, how='left')
    goal_data['opp_def_kadro_avg'] = goal_data['opponent'].apply(
        lambda opp: get_opponent_def_avg_from_kadro(df_kadro, opp))

    # Overfitting'e neden olabilecek özellikleri kaldır, yeni özellikler ekle
    goal_data['shot_verimlilik'] = goal_data['shots_on_target'] / (goal_data['shots'] + 1)
    goal_data['xg_per_shot'] = goal_data['xg'] / (goal_data['shots'] + 0.01)

    # Özellikler
    goal_features = [
        'team', 'location', 'opponent', 'nationality', 'position',
        'xg', 'shots', 'shots_on_target', 'passes_completed',
        'progressive_passes', 'progressive_carries', 'take_ons_won', 'minutes',
        'opp_avg_blocks', 'opp_avg_interceptions', 'opp_def_kadro_avg',
        'shot_verimlilik', 'xg_per_shot'
    ]

    # Ön işleme
    cat_cols = ['team', 'location', 'opponent', 'nationality', 'position']
    num_cols = [col for col in goal_features if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

    X = goal_data[goal_features]
    y = np.log1p(goal_data['goals'])  # Log dönüşümü

    # Zaman temelli veri bölme
    goal_data = goal_data.sort_values('match_date')
    X_transformed = preprocessor.fit_transform(X)
    test_size = int(len(goal_data) * 0.2)
    X_train, X_test = X_transformed[:-test_size], X_transformed[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    # Erken durdurma için validation seti
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

    # Model - Overfitting'i önleyici parametrelerle
    model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        gamma=0.5,
        reg_alpha=1,
        reg_lambda=1,
        min_child_weight=3,
        early_stopping_rounds=20,
        eval_metric='mae',
        random_state=42
    )

    # Model eğitimi
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=10
    )

    # Değerlendirme
    y_pred = np.expm1(model.predict(X_test))  # Log dönüşümünü geri al
    y_test = np.expm1(y_test)

    print("\n⚽ Gol Modeli Performansı:")
    print("Ortalama Mutlak Hata (MAE):", mean_absolute_error(y_test, y_pred))
    print("R² Skoru:", r2_score(y_test, y_pred))

    # Özellik önemini göster
    plot_feature_importance(model, preprocessor, goal_features, "Gol Modeli")

    return model, preprocessor, goal_features


def train_assist_model(df, df_kadro):
    """Asist tahmini modelini eğitir (overfitting'e karşı optimize edilmiş)"""
    print("\n🎯 Asist Modeli Eğitiliyor...")

    # Veri hazırlama
    assist_data = df[df['position'].isin(OFFENSIVE_POSITIONS) & (df['minutes'] > 10)].copy()

    # Savunma istatistiklerini ekle
    defense_means = get_opponent_defense_averages(df)
    assist_data = assist_data.merge(defense_means, left_on='opponent', right_index=True, how='left')
    assist_data['opp_def_kadro_avg'] = assist_data['opponent'].apply(
        lambda opp: get_opponent_def_avg_from_kadro(df_kadro, opp))

    # Özellikler
    assist_features = [
        'team', 'location', 'opponent', 'nationality', 'position',
        'xg_assist', 'passes_completed', 'passes', 'passes_pct',
        'progressive_passes', 'carries', 'progressive_carries', 'minutes',
        'opp_avg_interceptions', 'opp_def_kadro_avg'
    ]

    # Ön işleme
    cat_cols = ['team', 'location', 'opponent', 'nationality', 'position']
    num_cols = [col for col in assist_features if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

    X = assist_data[assist_features]
    y = np.log1p(assist_data['assists'])  # Log dönüşümü

    # Zaman temelli veri bölme
    assist_data = assist_data.sort_values('match_date')
    X_transformed = preprocessor.fit_transform(X)
    test_size = int(len(assist_data) * 0.2)
    X_train, X_test = X_transformed[:-test_size], X_transformed[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    # Model - Overfitting'i önleyici parametrelerle
    model = XGBRegressor(
        objective='count:poisson',  # Asist sayısal veri olduğu için
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.3,
        reg_alpha=0.8,
        reg_lambda=0.8,
        min_child_weight=2,
        random_state=42
    )

    # Model eğitimi
    model.fit(X_train, y_train)

    # Değerlendirme
    y_pred = np.expm1(model.predict(X_test))  # Log dönüşümünü geri al
    y_test = np.expm1(y_test)

    print("\n🎯 Asist Modeli Performansı:")
    print("Ortalama Mutlak Hata (MAE):", mean_absolute_error(y_test, y_pred))
    print("R² Skoru:", r2_score(y_test, y_pred))

    # Özellik önemini göster
    plot_feature_importance(model, preprocessor, assist_features, "Asist Modeli")

    return model, preprocessor, assist_features


def train_score_model(df, df_kadro):
    """Skor tahmini modelini eğitir (overfitting'e karşı optimize edilmiş)"""
    print("\n📊 Skor Modeli Eğitiliyor...")

    # Veri hazırlama
    team_data = df.drop_duplicates(subset=['match_date', 'team']).copy()

    # Takım istatistikleri
    team_stats = df.groupby('team').agg({
        'xg': 'mean',
        'xg_team': 'mean',
        'goals': 'mean',
        'shots_on_target': 'mean',
        'passes_pct': 'mean'
    }).add_prefix('team_avg_')

    team_data = team_data.merge(team_stats, left_on='team', right_index=True, how='left')

    # Rakip istatistikleri
    opponent_stats = df.groupby('team').agg({
        'xg': 'mean',
        'goals': 'mean',
        'shots_on_target': 'mean',
        'interceptions': 'mean',
        'blocks': 'mean'
    }).add_prefix('opp_avg_')

    team_data = team_data.merge(opponent_stats, left_on='opponent', right_index=True, how='left')

    # Kadro bazlı takım güçleri
    team_data['team_atk_guc'] = team_data['team'].apply(
        lambda t: get_team_attack_defense_stats(df_kadro, t)[0])
    team_data['opp_def_guc'] = team_data['opponent'].apply(
        lambda o: get_team_attack_defense_stats(df_kadro, o)[3])

    # Özellikler
    score_features = [
        'team', 'location', 'opponent', 'league',
        'team_avg_xg', 'team_avg_xg_team', 'team_avg_shots_on_target',
        'opp_avg_xg', 'opp_avg_goals', 'opp_avg_interceptions', 'opp_avg_blocks',
        'team_atk_avg', 'team_def_avg',
        'effective_team_attack', 'effective_opp_defense',
        'team_league_factor', 'opp_league_factor'
    ]

    # Ön işleme
    cat_cols = ['team', 'location', 'opponent', 'league']
    num_cols = [col for col in score_features if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

    X = team_data[score_features]
    y = team_data['team_score']

    X_transformed = preprocessor.fit_transform(X)

    # Zaman temelli veri bölme
    team_data = team_data.sort_values('match_date')
    test_size = int(len(team_data) * 0.2)
    X_train, X_test = X_transformed[:-test_size], X_transformed[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    # Model - Overfitting'i önleyici parametrelerle
    model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.3,
        reg_alpha=0.8,
        reg_lambda=0.8,
        min_child_weight=2,
        random_state=42
    )

    # Model eğitimi
    model.fit(X_train, y_train)

    # Değerlendirme
    y_pred = model.predict(X_test)

    print("\n📊 Skor Modeli Performansı:")
    print("Ortalama Mutlak Hata (MAE):", mean_absolute_error(y_test, y_pred))
    print("R² Skoru:", r2_score(y_test, y_pred))

    # Özellik önemini göster
    plot_feature_importance(model, preprocessor, score_features, "Skor Modeli")

    return model, preprocessor, score_features
def get_latest_opponent_defense(df, opponent):
    opponent = normalize_name(opponent)
    subset = df[(df['team'] == opponent) & (df['minutes'] > 10)]
    if subset.empty:
        return {'opp_avg_blocks': 1.5, 'opp_avg_interceptions': 1.5}
    return {
        'opp_avg_blocks': subset['blocks'].mean(),
        'opp_avg_interceptions': subset['interceptions'].mean()
    }


def get_player_input(df_maclar, df_kadro, player, team, opponent, location, features):
    player = normalize_name(player)
    team = normalize_name(team)
    opponent = normalize_name(opponent)

    pdata = df_maclar[(df_maclar['player'] == player) & (df_maclar['minutes'] > 10)].sort_values('match_date')
    if pdata.empty:
        return None
    added_later = ['opp_def_kadro_avg']
    available_features = [f for f in features if f in pdata.columns]
    numeric_features = [f for f in available_features if
                        f not in ['team', 'location', 'opponent', 'nationality', 'position'] and f not in added_later]
    means = pdata[numeric_features].mean()
    last_row = pdata.iloc[-1]
    defense_stats = get_latest_opponent_defense(df_maclar, opponent)
    def_avg_kadro = get_opponent_def_avg_from_kadro(df_kadro, opponent)
    input_data = means.to_dict()
    input_data.update({
        'team': team, 'location': location, 'opponent': opponent,
        'nationality': last_row['nationality'], 'position': last_row['position'],
        **defense_stats, 'opp_def_kadro_avg': def_avg_kadro
    })
    return input_data


def predict_player(player, team, opponent, location, df_maclar, df_kadro, models, preprocessors, features_list):
    """
    Güncellenmiş predict_player fonksiyonu - 3 ayrı model kullanır
    models: [goal_model, assist_model, score_model]
    preprocessors: [goal_preprocessor, assist_preprocessor, score_preprocessor]
    features_list: [goal_features, assist_features, score_features]
    """
    original_name = player
    player_norm = normalize_name(player)

    # Modelleri ve preprocessor'ları ayır
    goal_model, assist_model, _ = models
    goal_preprocessor, assist_preprocessor, _ = preprocessors
    goal_features, assist_features, _ = features_list

    # Gol tahmini için veri hazırla
    goal_data = get_player_input(df_maclar, df_kadro, player_norm, team, opponent, location, goal_features)
    # Asist tahmini için veri hazırla
    assist_data = get_player_input(df_maclar, df_kadro, player_norm, team, opponent, location, assist_features)

    if goal_data is None or assist_data is None:
        print(f"{original_name} için yeterli veri yok")
        return 0, 0  # Varsayılan değerler döndür

    if goal_data['position'] not in OFFENSIVE_POSITIONS:
        print(f"{original_name} için Beklenen Gol: 0.00, Asist: 0.00")
        return 0, 0  # Ofansif olmayan oyuncular için 0 döndür

    # Gol tahmini yap
    X_goal = goal_preprocessor.transform(pd.DataFrame([goal_data]))
    xg = max(0, goal_model.predict(X_goal)[0])  # Negatif olmamasını garanti et

    # Asist tahmini yap
    X_assist = assist_preprocessor.transform(pd.DataFrame([assist_data]))
    assist = max(0, assist_model.predict(X_assist)[0])  # Negatif olmamasını garanti et

    # Orijinal oyuncu adını bul
    match = df_kadro[df_kadro["OyuncuAdi"].apply(normalize_name) == player_norm]["OyuncuAdi"]
    display_name = match.values[0] if not match.empty else original_name

    print(f"{display_name} → xG: {xg:.2f}, Asist: {assist:.2f}")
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
    defenders = lineup[1:1+df_count]
    midfielders = lineup[1+df_count:1+df_count+mf_count]
    forwards = lineup[1+df_count+mf_count:]

    lines = []
    lines.append(f"       [G] {gk}")
    lines.append("[D] " + "    ".join(defenders))
    lines.append("[M] " + "    ".join(midfielders))
    lines.append("[F] " + "    ".join(forwards))
    return "\n".join(lines)

def predict_team_score_by_xg(team_name, opponent_name, df_maclar, df_kadro, lineup, verbose=True):
    # Takım isimlerini normalize et
    team_name = normalize_name(team_name)
    opponent_name = normalize_name(opponent_name)

    # Eğer lineup listeyse her bir oyuncuyu normalize et
    if isinstance(lineup, (list, np.ndarray)):
        lineup = [normalize_name(p) for p in lineup]
    else:
        lineup = [normalize_name(str(lineup))]

    # İlk 11 oyuncuları için kadro filtresi
    kadro_11 = df_kadro[
        (df_kadro['Takım'].apply(normalize_name) == team_name) &
        (df_kadro['OyuncuAdi'].apply(normalize_name).isin(lineup))
    ].copy()

    # Atak ve defans oyuncularını ayır
    atk_df = kadro_11[kadro_11['Mevki'] == 'F'].copy()
    def_df = kadro_11[kadro_11['Mevki'] == 'D'].copy()

    # Numeric dönüşüm
    atk_df['ATTH'] = pd.to_numeric(atk_df['ATTH'], errors='coerce')
    def_df['DEF'] = pd.to_numeric(def_df['DEF'], errors='coerce')

    atk_avg = atk_df['ATTH'].dropna().mean() if not atk_df.empty else 0
    def_avg = def_df['DEF'].dropna().mean() if not def_df.empty else 0

    # xG ortalaması (geçmiş maçlardan)
    base_xg = (
        df_maclar[df_maclar['team'].apply(normalize_name) == team_name]
        .drop_duplicates(subset=['match_date', 'team'])['xg_team']
        .mean()
    )

    # Rakip takımın defans gücü
    _, _, _, opponent_def_avg, _, _ = get_team_attack_defense_stats(df_kadro, opponent_name)

    # xG ayarlaması
    xg_adjustment = (atk_avg - opponent_def_avg) * 0.03
    xg_avg = base_xg + xg_adjustment

    # Gol ortalaması (Poisson λ)
    lam = (
        0.50 * xg_avg +
        0.015 * atk_avg +
        0.010 * def_avg -
        0.020 * opponent_def_avg
    )
    lam = max(0.3, lam)  # Minimum 0.3

    if verbose:
        print(f"\n⚽ {team_name} skor modeli:")
        print(f"   xG ortalaması         = {xg_avg:.2f}")
        print(f"   Atak ortalama         = {atk_avg:.2f}")
        print(f"   Defans ortalama       = {def_avg:.2f}")
        print(f"   Rakip DEF ortalama    = {opponent_def_avg:.2f}")
        print(f"   → λ (gol ort.)        = {lam:.2f}")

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
    gs = GridSpec(4, 2, figure=fig, height_ratios=[0.5, 1, 1, 1.5])  # 4 satır yaptık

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
        ["⚽ ATTACK", f"{home_stats[0]:.1f}", f"{away_stats[0]:.1f}"],
        ["🛡 DEFENSE", f"{home_stats[3]:.1f}", f"{away_stats[3]:.1f}"],
        ["⭐ OVERALL", f"{(home_stats[0] + home_stats[3]) / 2:.1f}", f"{(away_stats[0] + away_stats[3]) / 2:.1f}"]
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

    # Goal Distribution (Yeni Eklenen Kısım)
    ax_goal_dist = fig.add_subplot(gs[3, :])  # Tüm genişliği kaplasın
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


def prepare_team_input(team, opponent, location, df_maclar, df_kadro, lineup):
    """
    Takım seviyesinde skor tahmini için giriş verisini hazırlar.
    Lig katsayıları entegre edilmiştir.
    """
    # Lig güç katsayıları
    league_factor_map = {
        'Premier League': 1.00,
        'La Liga': 0.90,
        'Bundesliga': 0.80,
        'Serie A': 0.70,
        'Ligue 1': 0.70
    }

    team = normalize_name(team)
    opponent = normalize_name(opponent)

    # Temel bilgiler
    team_league = df_maclar[df_maclar['team'] == team]['league'].iloc[0] if not df_maclar[df_maclar['team'] == team].empty else 'Unknown'
    opponent_league = df_maclar[df_maclar['team'] == opponent]['league'].iloc[0] if not df_maclar[df_maclar['team'] == opponent].empty else 'Unknown'

    team_factor = league_factor_map.get(team_league, 0.80)  # Varsayılan: 0.80
    opp_factor = league_factor_map.get(opponent_league, 0.80)

    team_data = {
        'team': team,
        'location': location,
        'opponent': opponent,
        'league': team_league,
        'team_league_factor': team_factor,
        'opp_league_factor': opp_factor
    }

    # Takım istatistikleri (ortalama)
    team_stats = df_maclar[df_maclar['team'] == team].agg({
        'xg': 'mean',
        'xg_team': 'mean',
        'goals': 'mean',
        'shots_on_target': 'mean',
        'passes_pct': 'mean'
    }).to_dict()

    team_data.update({f'team_avg_{k}': v for k, v in team_stats.items()})

    # Rakip istatistikleri
    opponent_stats = df_maclar[df_maclar['team'] == opponent].agg({
        'xg': 'mean',
        'goals_conceded': 'mean',
        'shots_on_target': 'mean',
        'interceptions': 'mean'
    }).to_dict()

    team_data.update({f'opp_avg_{k}': v for k, v in opponent_stats.items()})

    # Kadro bazlı istatistikler
    lineup_players = [normalize_name(p) for p in lineup]
    kadro_11 = df_kadro[
        (df_kadro['Takım'].apply(normalize_name) == team) &
        (df_kadro['OyuncuAdi'].apply(normalize_name).isin(lineup_players))
    ].copy()

    atk_df = kadro_11[kadro_11['Mevki'] == 'F'].copy()
    def_df = kadro_11[kadro_11['Mevki'] == 'D'].copy()

    atk_df['ATTH'] = pd.to_numeric(atk_df['ATTH'], errors='coerce')
    def_df['DEF'] = pd.to_numeric(def_df['DEF'], errors='coerce')

    team_atk_avg = atk_df['ATTH'].dropna().mean() if not atk_df.empty else 0
    team_def_avg = def_df['DEF'].dropna().mean() if not def_df.empty else 0

    team_data['team_atk_avg'] = team_atk_avg
    team_data['team_def_avg'] = team_def_avg

    # Rakip savunma ortalaması
    _, _, _, opp_def_avg, _, _ = get_team_attack_defense_stats(df_kadro, opponent)
    team_data['opp_def_kadro_avg'] = opp_def_avg

    # ✅ Lig katsayılarını kullanarak efektif değerler
    team_data['effective_team_attack'] = (team_data['team_avg_xg'] * team_factor) + (team_atk_avg * 0.3)
    team_data['effective_opp_defense'] = (opp_def_avg * opp_factor)

    return pd.DataFrame([team_data])


def simulate_match_gui_terminal_input(df_maclar, df_kadro, models, preprocessors, features_list):
    """
    Güncellenmiş simulate fonksiyonu - 3 ayrı model kullanır
    models: [goal_model, assist_model, score_model]
    preprocessors: [goal_preprocessor, assist_preprocessor, score_preprocessor]
    features_list: [goal_features, assist_features, score_features]
    """
    # Modelleri ve preprocessor'ları ayır
    goal_model, assist_model, score_model = models
    goal_preprocessor, assist_preprocessor, score_preprocessor = preprocessors
    goal_features, assist_features, score_features = features_list

    # Takım seçimi
    teams_df = df_maclar[['team', 'league']].drop_duplicates().dropna()
    teams_df['team'] = teams_df['team'].apply(normalize_name)
    league_team_map = {l: sorted(teams_df[teams_df['league'] == l]['team'].tolist()) for l in
                       teams_df['league'].unique()}

    team_map = {}
    idx = 1
    print("\n📋 Teams:")
    for league, teams in league_team_map.items():
        print(f"\n🏆 {league}:")
        for i in range(0, len(teams), 6):
            line = ''
            for team in teams[i:i + 6]:
                team_map[str(idx)] = team
                line += f"{str(idx).rjust(2)}. {team:<18} "
                idx += 1
            print(line.strip())

    # Kullanıcı girişi al
    h = input("\nHome team number: ").strip()
    a = input("Away team number: ").strip()

    if h not in team_map or a not in team_map:
        show_in_gui("❌ Invalid team selection.")
        return

    home_team, away_team = team_map[h], team_map[a]

    # Kadro seçimi
    print(f"\n📌 {home_team.upper()} lineup selection:")
    home_lineup, home_form = select_lineup(df_kadro, home_team)
    print(f"\n📌 {away_team.upper()} lineup selection:")
    away_lineup, away_form = select_lineup(df_kadro, away_team)

    # Takım istatistikleri
    home_stats = get_team_attack_defense_stats(df_kadro, home_team)
    away_stats = get_team_attack_defense_stats(df_kadro, away_team)

    # Atak ve defans gücü
    home_atk, _, _, home_def, _, _ = home_stats
    away_atk, _, _, away_def, _, _ = away_stats

    # Simülasyon
    n_simulations = 1000
    home_scores = []
    away_scores = []

    for _ in range(n_simulations):
        # Ev sahibi input
        home_input = prepare_team_input(home_team, away_team, 'home', df_maclar, df_kadro, home_lineup)
        home_input['team_atk_guc'] = home_atk
        home_input['opp_def_guc'] = away_def

        # Deplasman input
        away_input = prepare_team_input(away_team, home_team, 'away', df_maclar, df_kadro, away_lineup)
        away_input['team_atk_guc'] = away_atk
        away_input['opp_def_guc'] = home_def

        # Skor tahminleri
        X_home = score_preprocessor.transform(home_input[score_features])
        home_score = max(0, int(round(score_model.predict(X_home)[0])))
        home_scores.append(home_score)

        X_away = score_preprocessor.transform(away_input[score_features])
        away_score = max(0, int(round(score_model.predict(X_away)[0])))
        away_scores.append(away_score)

    # Sonuç analizi
    score_combinations = Counter(zip(home_scores, away_scores))
    most_common = score_combinations.most_common(1)[0][0]
    home_wins = sum(h > a for h, a in zip(home_scores, away_scores))
    away_wins = sum(a > h for h, a in zip(home_scores, away_scores))
    draws = sum(h == a for h, a in zip(home_scores, away_scores))

    # Rapor oluştur
    sim_img_str = generate_match_report(
        home_team=home_team,
        away_team=away_team,
        home_stats=home_stats,
        away_stats=away_stats,
        home_scores=home_scores,
        away_scores=away_scores,
        score_combinations=score_combinations
    )

    # Kadro raporu oluştur
    lineup_img_str = generate_lineup_report(
        home_team=home_team,
        away_team=away_team,
        home_lineup=home_lineup,
        away_lineup=away_lineup,
        home_form=home_form,
        away_form=away_form
    )

    # Simülasyon çıktısı
    sim_output = f"\n🏟 Simulation: {home_team} vs {away_team}\n"
    sim_output += f"{home_team} Attack: {home_stats[0]:.1f}, Defense: {home_stats[3]:.1f}\n"
    sim_output += f"{away_team} Attack: {away_stats[0]:.1f}, Defense: {away_stats[3]:.1f}\n\n"
    sim_output += f"📊 {n_simulations} Simulation Results:\n"
    sim_output += f"   {home_team} Avg Goals: {np.mean(home_scores):.2f}\n"
    sim_output += f"   {away_team} Avg Goals: {np.mean(away_scores):.2f}\n\n"
    sim_output += f"🏆 Match Outcome Probabilities:\n"
    sim_output += f"   {home_team} Win: {home_wins / n_simulations * 100:.1f}%\n"
    sim_output += f"   {away_team} Win: {away_wins / n_simulations * 100:.1f}%\n"
    sim_output += f"   Draw: {draws / n_simulations * 100:.1f}%\n\n"
    sim_output += f"🎯 Most Likely Score: {home_team} {most_common[0]} - {most_common[1]} {away_team}\n"

    # Oyuncu xG değerleri
    lineup_output = "\n📋 PLAYER xG VALUES\n\n"
    lineup_output += f"🔵 {home_team.upper()}:\n"

    home_player_xgs = []
    for player in home_lineup:
        xg, _ = predict_player(player, home_team, away_team, 'home',
                               df_maclar, df_kadro,
                               [goal_model, assist_model, score_model],
                               [goal_preprocessor, assist_preprocessor, score_preprocessor],
                               [goal_features, assist_features, score_features])
        home_player_xgs.append(f"{player}: {xg:.2f} xG")

    lineup_output += "\n".join(home_player_xgs) + "\n\n"

    lineup_output += f"🔴 {away_team.upper()}:\n"

    away_player_xgs = []
    for player in away_lineup:
        xg, _ = predict_player(player, away_team, home_team, 'away',
                               df_maclar, df_kadro,
                               [goal_model, assist_model, score_model],
                               [goal_preprocessor, assist_preprocessor, score_preprocessor],
                               [goal_features, assist_features, score_features])
        away_player_xgs.append(f"{player}: {xg:.2f} xG")

    lineup_output += "\n".join(away_player_xgs) + "\n"

    # Sonuçları göster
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

    # Modelleri ayrı ayrı eğit
    print("\nTraining Goal Model...")
    goal_model, goal_preprocessor, goal_features = train_goal_model(df_maclar,df_kadro)

    print("\nTraining Assist Model...")
    assist_model, assist_preprocessor, assist_features = train_assist_model(df_maclar,df_kadro)

    print("\nTraining Score Model...")
    score_model, score_preprocessor, score_features = train_score_model(df_maclar,df_kadro)

    # Modelleri kaydet
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(goal_model, f"goal_model_{ts}.joblib")
    joblib.dump(assist_model, f"assist_model_{ts}.joblib")
    joblib.dump(score_model, f"score_model_{ts}.joblib")

    # Preprocessor'ları kaydet
    joblib.dump(goal_preprocessor, f"goal_preprocessor_{ts}.joblib")
    joblib.dump(assist_preprocessor, f"assist_preprocessor_{ts}.joblib")
    joblib.dump(score_preprocessor, f"score_preprocessor_{ts}.joblib")

    # Özellik listelerini kaydet
    joblib.dump(goal_features, f"goal_features_{ts}.joblib")
    joblib.dump(assist_features, f"assist_features_{ts}.joblib")
    joblib.dump(score_features, f"score_features_{ts}.joblib")

    # Simülasyonu çalıştır (gerekirse predict_player fonksiyonunu da güncellemelisiniz)
    simulate_match_gui_terminal_input(df_maclar, df_kadro,
                                      [goal_model, assist_model, score_model],
                                      [goal_preprocessor, assist_preprocessor, score_preprocessor],
                                      [goal_features, assist_features, score_features])
if __name__ == '__main__':
    main()