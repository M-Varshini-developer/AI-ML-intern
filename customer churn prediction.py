import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score




# Sample dataset
data = {
    'Age':[25,35,45,30,50,40,29,60,55,33],
    'MonthlyCharges':[500,700,1000,600,1500,900,550,1800,1600,650],
    'Tenure':[12,24,36,18,60,48,15,72,65,20],
    'Churn':[0,0,1,0,1,1,0,1,1,0]
}

df = pd.DataFrame(data)

X = df[['Age','MonthlyCharges','Tenure']]
y = df['Churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# Train
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train,y_train)

# Predict
y_pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))

# New Customer
new_customer = pd.DataFrame({
    'Age':[42],
    'MonthlyCharges':[1200],
    'Tenure':[30]
})

prediction = model.predict(new_customer)

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("Customer Likely To Leave")
else:
    print("Customer Will Stay")

churn_count = df['Churn'].value_counts()

plt.bar(
    ['Stay', 'Leave'],
    [churn_count.get(0, 0), churn_count.get(1, 0)]
)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")
plt.show()