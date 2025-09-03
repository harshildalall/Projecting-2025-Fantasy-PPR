import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import requests
from bs4 import BeautifulSoup
import warnings
import sys
warnings.filterwarnings('ignore')
import math

#function to scrape data for a given year
def scrape_year_data(year):
    url = f"https://www.pro-football-reference.com/years/{year}/fantasy.htm"
    try:
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', id='fantasy')
        if not table:
            raise Exception(f"Fantasy table not found for {year}")
        
        df = pd.read_html(str(table), flavor='bs4')[0]
        df.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col for col in df.columns]
        
        columns_to_keep = ['Unnamed: 0_level_0_Rk', 'Unnamed: 1_level_0_Player', 'Unnamed: 2_level_0_Tm', 
                           'Unnamed: 3_level_0_FantPos', 'Unnamed: 4_level_0_Age', 'Games_G',
                           'Passing_Yds', 'Passing_TD', 'Passing_Int',
                           'Rushing_Yds', 'Rushing_TD',
                           'Receiving_Rec', 'Receiving_Yds', 'Receiving_TD',
                           'Fumbles_FL', 'Fantasy_PPR', 'Fantasy_OvRank']
        df = df[columns_to_keep]
        
        df.columns = ['Rank', 'Player', 'Team', 'Position', 'Age', 'Games_G',
                      'Passing_Yds', 'Passing_TD', 'Passing_Int',
                      'Rushing_Yds', 'Rushing_TD',
                      'Receptions', 'Receiving_Yds', 'Receiving_TD',
                      'Fumbles_Lost', 'Fantasy_PPR', 'Overall_Rank']
        
        numeric_cols = ['Age', 'Games_G', 'Passing_Yds', 'Passing_TD', 'Passing_Int',
                        'Rushing_Yds', 'Rushing_TD',
                        'Receptions', 'Receiving_Yds', 'Receiving_TD',
                        'Fumbles_Lost', 'Fantasy_PPR', 'Overall_Rank']
        df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        #sort by ppr and take top 150 per year
        df = df.sort_values('Fantasy_PPR', ascending=False).head(150)
        df['Year'] = year
        
        return df
    
    except Exception as e:
        print(f"Error scraping {year}: {e}")
        return pd.DataFrame()

#collect data for 2023 and 2024
years = [2023, 2024]
dataframes = [scrape_year_data(year) for year in years]
df_all = pd.concat(dataframes, ignore_index=True)

#remove rows without ppr
df_all = df_all.dropna(subset=['Fantasy_PPR'])

#deduplicate players by keeping the most recent age, team, position and highest ppr
df_all_2024 = df_all[df_all['Year'] == 2024].sort_values('Fantasy_PPR', ascending=False)
df_all_2023 = df_all[df_all['Year'] == 2023].sort_values('Fantasy_PPR', ascending=False)
df_all_dedup = pd.concat([df_all_2024, df_all_2023]).drop_duplicates(subset=['Player'], keep='first')

#merge to keep the player's 2024 details and 2023 stats
df_all = df_all_dedup.merge(df_all, on='Player', how='left', 
                            suffixes=('_latest', ''))

#fill 2024 identity (age, team, position) and use 2023 stats where available
df_all['Age'] = df_all['Age_latest'].fillna(df_all['Age'])
df_all['Team'] = df_all['Team_latest'].fillna(df_all['Team'])
df_all['Position'] = df_all['Position_latest'].fillna(df_all['Position'])
for stat in ['Games_G', 'Passing_Yds', 'Passing_TD', 'Passing_Int',
             'Rushing_Yds', 'Rushing_TD', 'Receptions', 'Receiving_Yds', 'Receiving_TD',
             'Fumbles_Lost', 'Fantasy_PPR']:
    df_all[stat + '_2023'] = df_all[stat].where(df_all['Year'] == 2023, 0)
    df_all[stat + '_2024'] = df_all[stat].where(df_all['Year'] == 2024, 0)
    df_all[stat] = df_all[stat + '_2024'].fillna(df_all[stat + '_2023'])

#drop extra or repeating columns
df_all = df_all.drop(columns=[col for col in df_all.columns if col.endswith('_latest')])

#pivot data to get 2023 and 2024 stats per player
df_pivot = df_all.pivot_table(index=['Player', 'Team', 'Position', 'Age'], 
                              columns='Year', 
                              values=['Games_G', 'Passing_Yds', 'Passing_TD', 'Passing_Int',
                                      'Rushing_Yds', 'Rushing_TD', 'Receptions', 'Receiving_Yds', 'Receiving_TD',
                                      'Fumbles_Lost', 'Fantasy_PPR'],
                              aggfunc='first').reset_index()

#debug: Check pivoted players
#target_players = ['Josh Allen', 'Patrick Mahomes', 'Brock Purdy', 'David Njoku', 'George Kittle', 'Lamar Jackson', 'Mike Evans', 'Joe Burrow', 'Bijan Robinson', 'Saquon Barkley', 'Justin Jefferson', 'Tyreek Hill', 'Derrick Henry']
#print(f"Debug: After pivot - Players found: {', '.join(df_pivot[df_pivot['Player'].isin(target_players)]['Player'].tolist())}")

#flatten column names
df_pivot.columns = [f'{col[0]}_{col[1]}' if col[1] else col[0] for col in df_pivot.columns]
df_pivot.columns = [col.replace('_2023', '_2023') for col in df_pivot.columns]
df_pivot.columns = [col.replace('_2024', '_2024') for col in df_pivot.columns]

#handle missing values (players with only 2023 or 2024) with 0 for absent year
for stat in ['Games_G', 'Passing_Yds', 'Passing_TD', 'Passing_Int',
             'Rushing_Yds', 'Rushing_TD', 'Receptions', 'Receiving_Yds', 'Receiving_TD',
             'Fumbles_Lost', 'Fantasy_PPR']:
    df_pivot[f'{stat}_2023'] = df_pivot[f'{stat}_2023'].fillna(0)
    df_pivot[f'{stat}_2024'] = df_pivot[f'{stat}_2024'].fillna(0)

#calculate progression, treating 0 as baseline for single-season players
for stat in ['Passing_Yds', 'Passing_TD', 'Passing_Int',
             'Rushing_Yds', 'Rushing_TD', 'Receptions', 'Receiving_Yds', 'Receiving_TD',
             'Fumbles_Lost']:
    df_pivot[f'Progression_{stat}'] = df_pivot[f'{stat}_2024'] - df_pivot[f'{stat}_2023']

#use scraped Fantasy_PPR_2024 to ensure accuracy
df_pivot['Fantasy_PPR_2024'] = df_pivot['Fantasy_PPR_2024']

#features to use in 2025 projections
features = ['Age', 'Passing_Yds_2024', 'Passing_TD_2024', 'Passing_Int_2024',
            'Rushing_Yds_2024', 'Rushing_TD_2024', 'Receptions_2024', 'Receiving_Yds_2024', 'Receiving_TD_2024',
            'Fumbles_Lost_2024',
            'Progression_Passing_Yds', 'Progression_Passing_TD', 'Progression_Passing_Int',
            'Progression_Rushing_Yds', 'Progression_Rushing_TD', 'Progression_Receptions', 'Progression_Receiving_Yds',
            'Progression_Receiving_TD', 'Progression_Fumbles_Lost']
targets = ['Passing_Yds', 'Passing_TD', 'Passing_Int', 'Rushing_Yds', 'Rushing_TD',
           'Receptions', 'Receiving_Yds', 'Receiving_TD', 'Fumbles_Lost']

#coding position by numbers
position_map = {'QB': 0, 'RB': 1, 'WR': 2, 'TE': 3}
df_pivot['Position'] = df_pivot['Position'].map(position_map).fillna(-1).astype(int)

#prepare data and train models for each stat
models = {}
for target in targets:
    X = df_pivot[features].fillna(0)  #fill NaN with 0 for features
    y = df_pivot[f'{target}_2024'].fillna(0)  #fill NaN with 0 for target
    
    tscv = TimeSeriesSplit(n_splits=4)
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    mse_scores = []
    r2_scores = []
    
    for train_index, test_index in tscv.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse_scores.append(mean_squared_error(y_test, y_pred))
        r2_scores.append(r2_score(y_test, y_pred))
    
    models[target] = model
    print(f"Model for {target} - Cross-validated MSE: {np.mean(mse_scores):.2f} (+/- {np.std(mse_scores):.2f})")
    print(f"Model for {target} - Cross-validated R²: {np.mean(r2_scores):.2f} (+/- {np.std(r2_scores):.2f})\n")

#calculate ppr from predicted stats using ppr scoring rules
def calculate_ppr(row):
    return (
        (row['Predicted_Passing_Yds'] / 25) +          #1 point per 25 passing yards
        (row['Predicted_Passing_TD'] * 4) +            #4 points per passing TD
        (row['Predicted_Passing_Int'] * -2) +          #-2 points per interception
        (row['Predicted_Rushing_Yds'] / 10) +          #1 point per 10 rushing yards
        (row['Predicted_Rushing_TD'] * 6) +            #6 points per rushing TD
        (row['Predicted_Receiving_Yds'] / 10) +        #1 point per 10 receiving yards
        (row['Predicted_Receiving_TD'] * 6) +          #6 points per receiving TD
        row['Predicted_Receptions'] +                  #1 point per reception (PPR)
        (row['Predicted_Fumbles_Lost'] * -2)           #-2 points per fumble lost
    )

#predict 2025 stats with adjusted growth/decline factors and realistic caps
X_2025 = df_pivot[features].fillna(0)
for target in targets:
    predictions = models[target].predict(X_2025)
    df_pivot[f'Predicted_{target}'] = predictions
    #apply position-specific growth/decline factors based on age and trends
    for index, row in df_pivot.iterrows():
        pos = row['Position']
        if pos == 0:  #QB
            if row['Age'] < 27 and any(row[f'Progression_{stat}'] > 0 for stat in ['Passing_Yds', 'Rushing_Yds']):
                age_factor = max(0, math.log(27 - row['Age'] + 1)) / math.log(6)
                df_pivot.at[index, f'Predicted_{target}'] *= min(1.15, 1.0 + 0.05 * age_factor)
            elif row['Age'] >= 27:
                age_factor = max(0, math.log(row['Age'] - 26)) / math.log(2)
                if 'Rushing' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= max(0.90, 1.0 - 0.05 * age_factor)  # 5% drop
                else:  #Passing stats
                    df_pivot.at[index, f'Predicted_{target}'] *= max(0.98, 1.0 - 0.01 * age_factor)
        elif pos == 1:  #RB
            if row['Age'] <= 26 and row['Player'] == 'Bijan Robinson':  #boom potential for Bijan
                age_factor = max(0, math.log(27 - row['Age'])) / math.log(4)
                growth_factor = min(1.50, 1.0 + 0.30 * age_factor)  #up to 50% increase
                if 'Rushing_Yds' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= growth_factor * 1.2
                elif 'Rushing_TD' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= growth_factor * 1.3
                elif 'Receptions' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= growth_factor * 1.1
            elif row['Age'] < 28 and any(row[f'Progression_{stat}'] > 0 for stat in ['Rushing_Yds', 'Receiving_Yds']):
                age_factor = max(0, math.log(28 - row['Age'] + 1)) / math.log(6)
                df_pivot.at[index, f'Predicted_{target}'] *= min(1.15, 1.0 + 0.05 * age_factor)
            elif row['Age'] >= 28:
                age_factor = max(0, math.log(row['Age'] - 27)) / math.log(3)
                decline_factor = max(0.90, 1.0 - 0.05 * age_factor)  #max 10% drop
                if 'Rushing_Yds' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.95
                elif 'Rushing_TD' in target or 'Receiving_TD' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.92
                elif 'Receptions' in target or 'Receiving_Yds' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.98
        elif pos == 2:  #WR
            if row['Age'] < 30 and any(row[f'Progression_{stat}'] > 0 for stat in ['Receiving_Yds', 'Receptions']):
                age_factor = max(0, math.log(30 - row['Age'] + 1)) / math.log(8)
                df_pivot.at[index, f'Predicted_{target}'] *= min(1.10, 1.0 + 0.03 * age_factor)
            elif row['Age'] >= 32:
                age_factor = max(0, math.log(row['Age'] - 31)) / math.log(2)
                decline_factor = max(0.90, 1.0 - 0.05 * age_factor)  #max 10% drop
                if 'Receiving_Yds' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.95
                elif 'Receiving_TD' in target or 'Receptions' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.92
        elif pos == 3:  #TE
            if row['Age'] < 32 and any(row[f'Progression_{stat}'] > 0 for stat in ['Receiving_Yds', 'Receptions']):
                age_factor = max(0, math.log(32 - row['Age'] + 1)) / math.log(8)
                df_pivot.at[index, f'Predicted_{target}'] *= min(1.10, 1.0 + 0.03 * age_factor)
            elif row['Age'] >= 32:
                age_factor = max(0, math.log(row['Age'] - 31)) / math.log(2)
                decline_factor = max(0.95, 1.0 - 0.03 * age_factor)  #max 5% drop
                if 'Receiving_Yds' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.98
                elif 'Receiving_TD' in target or 'Receptions' in target:
                    df_pivot.at[index, f'Predicted_{target}'] *= decline_factor * 0.97

#apply random variation to all stats for diversity, with decline protection
for target in targets:
    if 'Yds' in target:  #yards stats
        variance = 0.12
    elif 'TD' in target or 'Int' in target or 'Fumbles' in target:  #high impact stats
        variance = 0.15
    else:  #receptions
        variance = 0.12
    variation = np.random.normal(1, variance, len(df_pivot))
    #ensure variance doesn't exaggerate declines
    for index, row in df_pivot.iterrows():
        if row['Age'] >= 28 and row['Position'] == 1:  #RB decline protection
            variation[index] = max(0.90, variation[index])  #prevent drops below 10%
        elif row['Age'] >= 32 and row['Position'] in [2, 3]:  #WR/TE decline protection
            variation[index] = max(0.92, variation[index])  #prevent drops below 8%
    df_pivot[f'Predicted_{target}'] *= variation
    #round non-yardage stats to the nearest integer
    if target in ['Passing_TD', 'Passing_Int', 'Rushing_TD', 'Receiving_TD', 'Receptions', 'Fumbles_Lost']:
        df_pivot[f'Predicted_{target}'] = np.round(df_pivot[f'Predicted_{target}']).astype(int)

#cap predictions by position and apply realistic PPR ceilings
def cap_predictions(row):
    if row['Position'] != 0:  #QB is 0
        row['Predicted_Passing_Yds'] = 0
        row['Predicted_Passing_TD'] = 0
        row['Predicted_Passing_Int'] = 0
    #calculate PPR to apply ceilings
    ppr = calculate_ppr(row)
    if row['Position'] == 0:  #QB
        if ppr > 450 and row['Player'] not in ['Josh Allen', 'Patrick Mahomes', 'Lamar Jackson', 'Joe Burrow']:
            ppr = 450
    elif row['Position'] == 1:  #RB
        if ppr > 350 and row['Player'] != 'Bijan Robinson':
            ppr = 350
    elif row['Position'] == 2:  #WR
        if ppr > 400 and row['Player'] not in ['Justin Jefferson', 'Tyreek Hill']:
            ppr = 380
        elif ppr > 400:
            ppr = 400
    elif row['Position'] == 3:  #TE
        if ppr > 300:
            ppr = 300
    #adjust stats to match capped PPR (simplified proportional scaling)
    if ppr != calculate_ppr(row):
        scale_factor = ppr / calculate_ppr(row)
        for target in targets:
            if 'Yds' in target:
                row[f'Predicted_{target}'] *= scale_factor * 0.9  #slightly conservative on yards
            elif 'TD' in target or 'Receptions' in target:
                row[f'Predicted_{target}'] *= scale_factor
    return row

df_pivot = df_pivot.apply(cap_predictions, axis=1)

df_pivot['Predicted_Fantasy_PPR'] = df_pivot.apply(calculate_ppr, axis=1)

#rank by predicted 2025 PPR and by position
df_pivot = df_pivot.sort_values('Predicted_Fantasy_PPR', ascending=False)
df_pivot['Overall_Rank_2025'] = range(1, len(df_pivot) + 1)
df_pivot['Positional_Rank_2025'] = df_pivot.groupby('Position')['Predicted_Fantasy_PPR'].rank(ascending=False, method='min').astype(int)

#select relevant columns for output
output_df = df_pivot[['Player', 'Team', 'Position', 'Overall_Rank_2025', 'Positional_Rank_2025',
                     'Age', 'Passing_Yds_2024', 'Passing_TD_2024', 'Passing_Int_2024',
                     'Rushing_Yds_2024', 'Rushing_TD_2024', 'Receptions_2024', 'Receiving_Yds_2024', 'Receiving_TD_2024',
                     'Fumbles_Lost_2024', 'Fantasy_PPR_2024',
                     'Predicted_Passing_Yds', 'Predicted_Passing_TD', 'Predicted_Passing_Int',
                     'Predicted_Rushing_Yds', 'Predicted_Rushing_TD', 'Predicted_Receptions', 'Predicted_Receiving_Yds',
                     'Predicted_Receiving_TD', 'Predicted_Fumbles_Lost',
                     'Predicted_Fantasy_PPR']]

#debug: Check if target players are in output_df
#target_players = ['Josh Allen', 'Patrick Mahomes', 'Brock Purdy', 'David Njoku', 'George Kittle', 'Lamar Jackson', 'Mike Evans', 'Joe Burrow', 'Bijan Robinson', 'Saquon Barkley', 'Justin Jefferson', 'Tyreek Hill', 'Derrick Henry']
#missing_players = [p for p in target_players if p not in output_df['Player'].tolist()]
#if missing_players:
#    print(f"Debug: Missing players in output_df: {missing_players}")
#else:
#    print("Debug: All target players present in output_df")

#print formatted table for top 25 overall and top 5 by position
print("2025 Fantasy Football Predictions (Top 25 Overall and Top 5 by Position)")
print("-" * 150)
print(f"{'Rank':<6} {'Pos Rank':<9} {'Player':<20} {'Team':<5} {'Pos':<3} {'Age':>4} {'2024 PPR':>8} {'2025 Pred PPR':>12} {'Pass Yds':>8} {'Pass TD':>7} {'Int':>4} {'Rush Yds':>8} {'Rush TD':>7} {'Rec Yds':>8} {'Rec TD':>7} {'Rec':>5} {'Fum Lost':>9}")
print("-" * 150)

#top 25 overall
print("\nTop 25 Overall Players:")
for index, row in output_df.head(25).iterrows():
    ppr = calculate_ppr(row)  # Recalculate PPR for display to ensure consistency
    print(f"{row['Overall_Rank_2025']:<6} {row['Positional_Rank_2025']:<9} {row['Player'][:19]:<20} {row['Team']:<5} {row['Position']:<3} {row['Age']:>4.0f} {row['Fantasy_PPR_2024']:>8.1f} {ppr:>12.1f} {row['Predicted_Passing_Yds']:>8.0f} {row['Predicted_Passing_TD']:>7.0f} {row['Predicted_Passing_Int']:>4.0f} {row['Predicted_Rushing_Yds']:>8.0f} {row['Predicted_Rushing_TD']:>7.0f} {row['Predicted_Receiving_Yds']:>8.0f} {row['Predicted_Receiving_TD']:>7.0f} {row['Predicted_Receptions']:>5.0f} {row['Predicted_Fumbles_Lost']:>9.0f}")

#top 5 by position with explicit position mapping
position_map_reverse = {0: 'QB', 1: 'RB', 2: 'WR', 3: 'TE'}
print("\nTop 5 Players by Position:")
for pos_code, pos_name in position_map_reverse.items():
    pos_df = output_df[output_df['Position'] == pos_code].nsmallest(5, 'Positional_Rank_2025')
    if not pos_df.empty:
        print(f"\n{pos_name} Position:")
        for index, row in pos_df.iterrows():
            ppr = calculate_ppr(row)  # Recalculate PPR for display to ensure consistency
            print(f"{row['Overall_Rank_2025']:<6} {row['Positional_Rank_2025']:<9} {row['Player'][:19]:<20} {row['Team']:<5} {pos_name:<3} {row['Age']:>4.0f} {row['Fantasy_PPR_2024']:>8.1f} {ppr:>12.1f} {row['Predicted_Passing_Yds']:>8.0f} {row['Predicted_Passing_TD']:>7.0f} {row['Predicted_Passing_Int']:>4.0f} {row['Predicted_Rushing_Yds']:>8.0f} {row['Predicted_Rushing_TD']:>7.0f} {row['Predicted_Receiving_Yds']:>8.0f} {row['Predicted_Receiving_TD']:>7.0f} {row['Predicted_Receptions']:>5.0f} {row['Predicted_Fumbles_Lost']:>9.0f}")
print("-" * 150)

#interactive player lookup with quit option and deduplication
print("\nEnter a player name to get 2025 predictions (or type 'exit', 'quit', or 'q' to end, or press Ctrl+C to quit):")
try:
    while True:
        player_name = input("Player Name: ").strip()
        if player_name.lower() in ['exit', 'quit', 'q']:
            print("\nProgram terminated by user. Goodbye!")
            break
        
        #search and deduplicate by keeping the entry with highest 2024 PPR
        player_data = output_df[output_df['Player'].str.replace('*', '').str.contains(player_name.replace('*', ''), case=False, na=False, regex=False)]
        if player_data.empty:
            print(f"No data found for '{player_name}'. Please try again or check the spelling.")
            continue
        
        #keep only the entry with the highest 2024 PPR
        player_data = player_data.loc[player_data['Fantasy_PPR_2024'].idxmax()].to_frame().T
        print(f"Debug: Found 1 entry for '{player_name}'")
        
        for _, row in player_data.iterrows():
            growth = ((row['Predicted_Fantasy_PPR'] - row['Fantasy_PPR_2024']) / row['Fantasy_PPR_2024']) * 100 if row['Fantasy_PPR_2024'] > 0 else 0
            pos_name = position_map_reverse.get(row['Position'], 'UNK')
            
            #calculate 2025 PPR step-by-step for debugging
            pass_yards_points = row['Predicted_Passing_Yds'] / 25
            pass_td_points = row['Predicted_Passing_TD'] * 4
            pass_int_points = row['Predicted_Passing_Int'] * -2
            rush_yards_points = row['Predicted_Rushing_Yds'] / 10
            rush_td_points = row['Predicted_Rushing_TD'] * 6
            rec_yards_points = row['Predicted_Receiving_Yds'] / 10
            rec_td_points = row['Predicted_Receiving_TD'] * 6
            receptions_points = row['Predicted_Receptions']
            fumbles_points = row['Predicted_Fumbles_Lost'] * -2
            total_ppr = (pass_yards_points + pass_td_points + pass_int_points +
                        rush_yards_points + rush_td_points + rec_yards_points +
                        rec_td_points + receptions_points + fumbles_points)
            
            print("\n2025 Prediction for", row['Player'])
            print("-" * 100)
            print(f"{'Statistic':<25} {'2024 Value':>12} {'2025 Prediction':>15} {'2025 Points':>12}")
            print("-" * 100)
            print(f"{'Overall Rank':<25} {row['Overall_Rank_2025']:>12} {''} {''}")
            print(f"{'Positional Rank':<25} {row['Positional_Rank_2025']:>12} {''} {''}")
            print(f"{'PPR Points':<25} {row['Fantasy_PPR_2024']:>12.1f} {total_ppr:>15.1f} {total_ppr:>12.1f}")
            print(f"{'Passing Yards':<25} {row['Passing_Yds_2024']:>12.0f} {row['Predicted_Passing_Yds']:>15.0f} {pass_yards_points:>12.1f}")
            print(f"{'Passing TDs':<25} {row['Passing_TD_2024']:>12.0f} {row['Predicted_Passing_TD']:>15.0f} {pass_td_points:>12.1f}")
            print(f"{'Passing Ints':<25} {row['Passing_Int_2024']:>12.0f} {row['Predicted_Passing_Int']:>15.0f} {pass_int_points:>12.1f}")
            print(f"{'Rushing Yards':<25} {row['Rushing_Yds_2024']:>12.0f} {row['Predicted_Rushing_Yds']:>15.0f} {rush_yards_points:>12.1f}")
            print(f"{'Rushing TDs':<25} {row['Rushing_TD_2024']:>12.0f} {row['Predicted_Rushing_TD']:>15.0f} {rush_td_points:>12.1f}")
            print(f"{'Receiving Yards':<25} {row['Receiving_Yds_2024']:>12.0f} {row['Predicted_Receiving_Yds']:>15.0f} {rec_yards_points:>12.1f}")
            print(f"{'Receiving TDs':<25} {row['Receiving_TD_2024']:>12.0f} {row['Predicted_Receiving_TD']:>15.0f} {rec_td_points:>12.1f}")
            print(f"{'Receptions':<25} {row['Receptions_2024']:>12.0f} {row['Predicted_Receptions']:>15.0f} {receptions_points:>12.1f}")
            print(f"{'Fumbles Lost':<25} {row['Fumbles_Lost_2024']:>12.0f} {row['Predicted_Fumbles_Lost']:>15.0f} {fumbles_points:>12.1f}")
            print(f"{'Growth from 2024 (%)':<25} {0:>12.1f} {growth:>15.1f} {''}")
            print("-" * 100)
except KeyboardInterrupt:
    print("\nProgram terminated by user. Goodbye!")
    sys.exit(0)

#save all 150 predictions to CSV
output_df.to_csv('top_150_fantasy_players_2025_predicted.csv', index=False)
print("2025 predictions saved to 'top_150_fantasy_players_2025_predicted.csv'")