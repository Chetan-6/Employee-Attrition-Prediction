import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from preprocess import load_data, preprocess_data

# Load data
df = load_data('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')

# Preprocess
df = preprocess_data(df)

selected_features = ['Age', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany']

X = df[selected_features]
y = df['Attrition']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save files
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("✅ Model trained successfully!")