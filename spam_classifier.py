import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Step 1: Dataset Load Kar Rahe Hain...")

# 1. CSV load karo - Ye TAB separated hai aur header nahi hai
df = pd.read_csv("spam.csv", sep='\t', header=None, names=['label', 'message'])

# 2. ham/spam ko 0/1 me convert karo
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 3. Koi null hai to hatao
df.dropna(inplace=True)

print("Dataset Loaded Successfully!")
print(f"Total Messages: {len(df)}")
print(f"Spam Messages: {len(df[df['label']==1])}")
print(f"Ham Messages: {len(df[df['label']==0])}")
print("-" * 40)

print("\nStep 2: Data ko Train-Test me Baant Rahe Hain...")
X = df['message']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify=y)

print("Step 3: Text ko Numbers me Convert Kar Rahe Hain...")
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Step 4: Model Train Kar Rahe Hain...")
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train_vec, y_train)

print("Step 5: testing model...")
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("-" * 40)

print("\nStep 6: testing new message...")
new_messages = [
    "Congratulations! You won a free iPhone 15. Click here to claim",
    "Hi, can we reschedule our meeting to 3pm?",
    "URGENT: Your account has been compromised. Verify now",
    "I'll call you later, I'm in a meeting",
    "FREE entry in 2 a wkly comp to win FA Cup final tkts"
]

new_vec = vectorizer.transform(new_messages)
predictions = model.predict(new_vec)

print("\n--- RESULTS ---")
for msg, pred in zip(new_messages, predictions):
    if pred == 1:
        result = "SPAM EMAIL"
    else:
        result = "NOT SPAM"
    
    print(f"Message: {msg}")
    print(f"Result: {result}\n")
print("\n" + "="*40)
print("check your message here!!")
print("="*40)

while True:
    user_msg = input("\nEnter message [type 'exit'to close]: ")

    if user_msg.lower() == 'exit':
        break

    if user_msg.strip() == "":
        continue

        print(user_msg)
        print(vectorizer.transform[user_msg].shape)

    # Predict karo
    user_vec = vectorizer.transform([user_msg])
    user_pred = model.predict(user_vec)[0]

    if user_pred == 1:
        print(f"Result: SPAM EMAIL ❌")
    else:
        print(f"Result: NOT SPAM ✅")