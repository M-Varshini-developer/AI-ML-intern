import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dataset
data = {
    'Income':[30000,50000,70000,25000,90000,80000,40000,100000,60000,35000],
    'CreditScore':[650,700,750,600,800,780,680,820,720,640],
    'LoanApproved':[0,1,1,0,1,1,0,1,1,0]
}

df = pd.DataFrame(data)

X = df[['Income','CreditScore']]
y = df['LoanApproved']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

# Train
model = LogisticRegression()
model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))

# New Applicant
new_applicant = [[75000,770]]

prediction = model.predict(new_applicant)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")