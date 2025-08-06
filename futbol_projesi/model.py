import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from datetime import datetime

OFFENSIVE_POSITIONS = ['F', 'FW', 'CF', 'ST', 'M', 'CM', 'AM', 'DM', 'RM', 'LM']

def load_data(filepath):
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    df["team"] = df["team"].str.lower()
    df["opponent"] = df["opponent"].str.lower()

    df[['home_score', 'away_score']] = df['score'].str.split(' - ', expand=True).astype(int)
    df['team_score'] = np.where(df['location'] == 'home', df['home_score'], df['away_score'])

    df = df.reset_index()
    df.fillna(0, inplace=True)
    return df

def get_opponent_defense_averages(df):
    return df.groupby('team')[['blocks', 'interceptions']].mean().add_prefix('opp_avg_')

def train_models(df):
    goal_data = df[df['position'].isin(OFFENSIVE_POSITIONS) & (df['minutes'] > 10)].copy()
    defense_means = get_opponent_defense_averages(df)
    goal_data = goal_data.merge(defense_means, left_on='opponent', right_index=True, how='left')

    features_to_keep = [
        'team', 'location', 'opponent', 'nationality', 'position',
        'xg', 'shots', 'shots_on_target', 'xg_assist', 'passes_completed',
        'passes', 'passes_pct', 'progressive_passes', 'carries',
        'progressive_carries', 'take_ons', 'take_ons_won', 'minutes',
        'opp_avg_blocks', 'opp_avg_interceptions', 'opp_def_kadro_avg'
    ]

    cat_cols = ['team', 'location', 'opponent', 'nationality', 'position']
    num_cols = [col for col in features_to_keep if col not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ])

    # Eksik olan 'opp_def_kadro_avg' sütununu dolduralım
    goal_data['opp_def_kadro_avg'] = goal_data['opponent'].apply(
        lambda opp: get_opponent_def_avg_from_kadro(df_kadro, opp)
    )

    X = goal_data[features_to_keep]
    y = goal_data[['goals', 'assists']]
    X_transformed = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

    model = MultiOutputRegressor(XGBRegressor(objective='reg:squarederror', random_state=42))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n🎯 Goal & Assist Model Performance")
    print("MAE (goals):", mean_absolute_error(y_test['goals'], y_pred[:, 0]))
    print("MAE (assists):", mean_absolute_error(y_test['assists'], y_pred[:, 1]))
    print("R² (goals):", r2_score(y_test['goals'], y_pred[:, 0]))
    print("R² (assists):", r2_score(y_test['assists'], y_pred[:, 1]))

    return model, preprocessor, features_to_keep

def save_all(model, preprocessor, features):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(model, f"goal_model_{ts}.joblib")
    joblib.dump(preprocessor, f"preprocessor_{ts}.joblib")
    joblib.dump(features, f"features_{ts}.joblib")

def get_latest_opponent_defense(df, opponent):
    subset = df[(df['team'] == opponent) & (df['minutes'] > 10)]
    if subset.empty:
        return {'opp_avg_blocks': 1.5, 'opp_avg_interceptions': 1.5}
    return {
        'opp_avg_blocks': subset['blocks'].mean(),
        'opp_avg_interceptions': subset['interceptions'].mean()
    }

def get_player_input(df_maclar, df_kadro, player, team, opponent, location, features):
    pdata = df_maclar[(df_maclar['player'] == player) & (df_maclar['minutes'] > 10)].sort_values('match_date')
    if pdata.empty:
        return None

    added_later = ['opp_def_kadro_avg']
    numeric_features = [f for f in features if f not in ['team', 'location', 'opponent', 'nationality', 'position'] and f not in added_later]

    means = pdata[numeric_features].mean()
    last_row = pdata.iloc[-1]

    defense_stats = get_latest_opponent_defense(df_maclar, opponent)
    def_avg_kadro = get_opponent_def_avg_from_kadro(df_kadro, opponent)

    input_data = means.to_dict()
    input_data.update({
        'team': team,
        'location': location,
        'opponent': opponent,
        'nationality': last_row['nationality'],
        'position': last_row['position'],
        **defense_stats,
        'opp_def_kadro_avg': def_avg_kadro
    })

    return input_data

def predict_player(player, team, opponent, location, df_maclar, df_kadro, model, preprocessor, features):
    data = get_player_input(df_maclar, df_kadro, player, team, opponent, location, features)
    if data is None:
        print(f"{player} için yeterli veri yok")
        return
    if data['position'] not in OFFENSIVE_POSITIONS:
        print(f"{player} için Beklenen Gol: 0.00, Asist: 0.00")
        return
    try:
        X = preprocessor.transform(pd.DataFrame([data]))
        pred = model.predict(X)[0]
        print(f"{player} ({team} vs {opponent}) → Gol: {max(0, pred[0]):.2f}, Asist: {max(0, pred[1]):.2f}")
    except Exception as e:
        print(f"{player} için tahmin yapılamadı: {e}")

def get_latest_team_players(df, team):
    latest_date = df[df['team'] == team]['match_date'].max()
    return df[(df['team'] == team) & (df['match_date'] == latest_date) & (df['minutes'] > 10)]['player'].unique()

def get_opponent_def_avg_from_kadro(df_kadro, opponent_name):
    _, _, _, def_avg, _, _ = get_team_attack_defense_stats(df_kadro, opponent_name)
    return def_avg

def get_team_attack_defense_stats(df_kadro, team_name):

    atk_df = df_kadro[(df_kadro['Takım'] == team_name) & (df_kadro['Mevki'].isin(['F']))].copy()
    def_df = df_kadro[(df_kadro['Takım'] == team_name) & (df_kadro['Mevki'].isin(['D']))].copy()

    atk_df[['ATTH']] = atk_df[['ATTH']].apply(pd.to_numeric, errors='coerce')
    def_df[['DEF']] = def_df[['DEF']].apply(pd.to_numeric, errors='coerce')

    atk_valid = atk_df.dropna(subset=['ATTH'])
    def_valid = def_df.dropna(subset=['DEF'])

    atk_total = atk_valid[['ATTH']].sum().sum()
    atk_count = len(atk_valid)
    atk_avg = atk_total / atk_count if atk_count > 0 else 0

    def_total = def_valid[['DEF']].sum().sum()
    def_count = len(def_valid)
    def_avg = def_total / def_count if def_count > 0 else 0



    return atk_avg, atk_total, atk_count, def_avg, def_total, def_count


def predict_team_score_by_xg(team_name, opponent_name, df_maclar, df_kadro, verbose=True):
    # Takımın maç bazlı xG ortalaması (duplikeleri kaldırarak)
    base_xg = (
        df_maclar[df_maclar['team'] == team_name]
        .drop_duplicates(subset=['match_date', 'team'])['xg_team']
        .mean()
    )

    # Kadro üzerinden atak ve defans skorları
    atk_avg, _, _, def_avg, _, _ = get_team_attack_defense_stats(df_kadro, team_name)
    _, _, _, opponent_def_avg, _, _ = get_team_attack_defense_stats(df_kadro, opponent_name)

    # xG'yi rakibin savunma gücüne göre ayarla
    xg_adjustment = (atk_avg - opponent_def_avg) * 0.03
    xg_avg = base_xg + xg_adjustment

    # Lambda hesapla (gol ort.)
    lam = (
            0.50 * xg_avg +  # xG etkisi azaltıldı
            0.015 * atk_avg +  # hücum katkısı arttı
            0.010 * def_avg -  # kendi defans kalitesi katkısı
            0.020 * opponent_def_avg  # rakip defans katkısı
    )
    lam = max(0.3, lam)  # minimum gol ortalaması

    # verbose=True ise bilgilendirme çıktısı
    if verbose:
        print(f"\n⚽ {team_name} skor modeli:")
        print(f"   xG ortalaması         = {xg_avg:.2f}")
        print(f"   Atak ortalama         = {atk_avg:.2f}")
        print(f"   Defans ortalama       = {def_avg:.2f}")
        print(f"   Rakip DEF ortalama    = {opponent_def_avg:.2f}")
        print(f"   → λ (gol ort.)        = {lam:.2f}")

    return np.random.poisson(lam)


def simulate_match(df_maclar, df_kadro, model, preprocessor, features):
    teams_df = df_maclar[['team', 'league']].drop_duplicates().dropna()
    league_team_map = {l: sorted(teams_df[teams_df['league'] == l]['team'].tolist()) for l in
                       teams_df['league'].unique()}

    team_map = {}
    idx = 1
    print("\n📋 Takımlar:")
    for league, teams in league_team_map.items():
        print(f"\n🏆 {league}:")
        for i in range(0, len(teams), 6):
            line = ''
            for team in teams[i:i + 6]:
                team_map[str(idx)] = team
                line += f"{str(idx).rjust(2)}. {team:<18} "
                idx += 1
            print(line.strip())

    h = input("\nEv sahibi takım numarası: ").strip()
    a = input("Deplasman takım numarası: ").strip()

    if h not in team_map or a not in team_map:
        print("❌ Geçersiz seçim.")
        return

    home_team, away_team = team_map[h], team_map[a]
    print(f"\n🏟 Simülasyon: {home_team} vs {away_team}\n")

    # Takım analizlerini göster
    print("⚽ Takım Performans Analizleri:")
    home_stats = get_team_attack_defense_stats(df_kadro, home_team)
    away_stats = get_team_attack_defense_stats(df_kadro, away_team)

    print(f"\n{home_team}:")
    print(f"  ⚽ Atak Gücü: {home_stats[0]:.1f}")
    print(f"  🛡 Defans Gücü: {home_stats[3]:.1f}")

    print(f"\n{away_team}:")
    print(f"  ⚽ Atak Gücü: {away_stats[0]:.1f}")
    print(f"  🛡 Defans Gücü: {away_stats[3]:.1f}")

    # 1000 simülasyon yap
    n_simulations = 1000
    home_scores = []
    away_scores = []

    print(f"\n🔮 {n_simulations} Simülasyon Çalıştırılıyor...")
    for i in range(n_simulations):
        home_scores.append(predict_team_score_by_xg(home_team, away_team, df_maclar, df_kadro, verbose=False))
        away_scores.append(predict_team_score_by_xg(away_team, home_team, df_maclar, df_kadro, verbose=False))

        if (i + 1) % 200 == 0:
            print(f"   {i + 1}/{n_simulations} tamamlandı...")

    # İstatistikleri hesapla
    from collections import Counter
    score_combinations = Counter(zip(home_scores, away_scores))
    most_common = score_combinations.most_common(1)[0][0]

    home_wins = sum(h > a for h, a in zip(home_scores, away_scores))
    away_wins = sum(a > h for h, a in zip(home_scores, away_scores))
    draws = sum(h == a for h, a in zip(home_scores, away_scores))

    # Sonuçları göster
    print(f"\n📊 {n_simulations} Simülasyon Sonucu:")
    print(f"   {home_team}:")
    print(f"      ⚽ Gol Ortalaması: {np.mean(home_scores):.2f}")
    print(f"      🔥 En Sık Attığı Gol Sayısı: {Counter(home_scores).most_common(1)[0][0]}")

    print(f"\n   {away_team}:")
    print(f"      ⚽ Gol Ortalaması: {np.mean(away_scores):.2f}")
    print(f"      🔥 En Sık Attığı Gol Sayısı: {Counter(away_scores).most_common(1)[0][0]}")

    print(f"\n🏆 Maç Sonucu Olasılıkları:")
    print(f"   {home_team} Kazanma: {home_wins / n_simulations * 100:.1f}%")
    print(f"   {away_team} Kazanma: {away_wins / n_simulations * 100:.1f}%")
    print(f"   Beraberlik: {draws / n_simulations * 100:.1f}%")

    print(f"\n🎯 En Olası Skor: {home_team} {most_common[0]} - {most_common[1]} {away_team}")
    print(f"   (Toplam simülasyonların %{score_combinations[most_common] / n_simulations * 100:.1f}'inde görüldü)")

    # Oyuncu tahminleri
    print(f"\n🔵 {home_team} Oyuncu Performans Tahminleri:")
    for p in get_latest_team_players(df_maclar, home_team):
        predict_player(p, home_team, away_team, "home", df_maclar, df_kadro, model, preprocessor, features)

    print(f"\n🔴 {away_team} Oyuncu Performans Tahminleri:")
    for p in get_latest_team_players(df_maclar, away_team):
        predict_player(p, away_team, home_team, "away", df_maclar, df_kadro, model, preprocessor, features)

def main():
    global df_kadro  # train_models içinde de kullanılıyor
    df_maclar = load_data("maclar.csv")
    df_kadro = pd.read_csv("oyuncular.csv", encoding="utf-8-sig")
    df_kadro["Takım"] = df_kadro["Takım"].str.lower()

    model, preprocessor, features = train_models(df_maclar)
    defense_means = get_opponent_defense_averages(df_maclar)
    df_maclar = df_maclar.merge(defense_means, left_on='opponent', right_index=True, how='left')

    save_all(model, preprocessor, features)
    simulate_match(df_maclar, df_kadro, model, preprocessor, features)

if __name__ == '__main__':
    main()