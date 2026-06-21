import pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Apne Database ki details yahan likhein
db_user = 'root'
db_password = 'newpassword' # Yahan apna password likhein!
db_host = 'localhost'
db_name = 'HotelManagement'

print("Connecting to database...")

try:
    # 2. Database connection banayein
    engine = create_engine(f"mysql+pymysql://{db_user}:{db_password}@{db_host}/{db_name}")

    # 3. SQL Query likhein (Jo humne pehle banayi thi)
    query = """
    SELECT check_in_date AS date, r.room_type, COUNT(res.reservation_id) AS demand_count
    FROM Reservations res
    JOIN Rooms r ON res.room_id = r.room_id
    WHERE res.status != 'Cancelled'
    GROUP BY check_in_date, r.room_type
    ORDER BY check_in_date ASC;
    """

    # 4. Query ko run karein aur data ko Pandas DataFrame mein save karein
    df = pd.read_sql(query, engine)

    print("\nConnection Successful! Yeh raha aapka data:")
    print("-" * 40)
    print(df.head()) # Yeh pehli 5 lines print karega
    print("-" * 40)

except Exception as e:
    print(f"\nError agaya: {e}")


print("\nData processing shuru ho rahi hai...")

# --- 1. Feature Engineering ---
# Date ko actual datetime objects mein convert karein
df['date'] = pd.to_datetime(df['date'])

# Date se mazeed features nikalein (din, maheena, weekend hai ya nahi)
df['day_of_week'] = df['date'].dt.dayofweek # 0=Monday, 6=Sunday
df['month'] = df['date'].dt.month
df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

# 'room_type' (Single, Double) ko numbers mein convert karein (One-Hot Encoding)
df = pd.get_dummies(df, columns=['room_type'], drop_first=False)

# Asal date column ko drop kar dein kyunki model ko sirf numbers chahiye
df_ml = df.drop(columns=['date'])

print("Features tayyar hain! Model training shuru ho rahi hai...")

# --- 2. Model Training ---
# Features (X) aur Target (y) alag karein
X = df_ml.drop(columns=['demand_count'])
y = df_ml['demand_count']

# Data ko train aur test mein split karein (80% training, 20% testing)
# Note: Kyunki hamare paas database mein filhal sirf 3 lines ka dummy data hai,
# yeh split bohot chota hoga, par pipeline 100% real world ke liye tayyar hai.
split_index = max(1, int(len(df_ml) * 0.8)) 
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Random Forest Model banayein aur train karein
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- 3. Testing & Results ---
# Test data par predictions karein
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print("\n" + "=" * 50)
print("✅ MODEL SUCCESSFULLY TRAINED!")
print(f"Model ki predictions average tor par {error:.2f} rooms demand se off hain.")
print("=" * 50)