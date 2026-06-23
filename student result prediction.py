import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load CSV
df = pd.read_csv("students.csv")

print(df.head())

# Create Result column from GPA
df['Result'] = (df['gpa'] >= 6).astype(int)

# Features and Target
X = df[['gpa']]
y = df['Result']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Input Register Number
reg_no = input("Enter Register Number: ")

student = df[df['regno'].astype(str) == reg_no]

if student.empty:
    print("Student Not Found")
else:
    gpa = student['gpa'].values[0]

    prediction = model.predict([[gpa]])

    print("\nStudent Name:", student['name'].values[0])
    print("Department:", student['department'].values[0])
    print("GPA:", gpa)

    if prediction[0] == 1:
        print("Result: PASS")
    else:
        print("Result: FAIL")

# Graph
result_count = df['Result'].value_counts()
print(result_count)

plt.bar(['Fail', 'Pass'], [result_count.get(0,0), result_count.get(1,0)])
plt.title("Pass vs Fail Students")
plt.xlabel("Result")
plt.ylabel("Count")
plt.show()