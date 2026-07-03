import tkinter as tk
from tkinter import messagebox
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
try:
    df = pd.read_csv("spam.csv", sep='\t', header=None, names=['label', 'message'])

    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    df.dropna(inplace=True)

except Exception as e:
    print(f"CSV me problem: {e}")
    exit()

vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
X = vectorizer.fit_transform(df['message'])
y = df['label']

model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X, y)

def check_spam():
    msg = entry.get()
    if msg == "":
        messagebox.showwarning("Empty", "Please enter message")
        return

    msg_vector = vectorizer.transform([msg])
    prediction = model.predict(msg_vector)[0]

    if prediction == 1:
        result = "SPAM EMAIL ❌"
        messagebox.showerror("Result", f"{result}\n\nMessage: {msg}")
    else:
        result = "NOT SPAM ✅"
        messagebox.showinfo("Result", f"{result}\n\nMessage: {msg}")

# --- GUI Design ---
root = tk.Tk()
root.title("Spam Email Classifier")
root.geometry("600x400")

tk.Label(root, text=" Spam Email Detector", font=("Arial",22, "bold"),fg="#0A66C2",).pack(pady=25)

tk.Label(root, text="Enter Message:", font=("Arial", 12)).pack(pady=10)
entry = tk.Entry(root, width=60, font=("Arial", 11))
entry.pack(pady=5)

tk.Button(root, text="Check Spam", command=check_spam, bg="#0A66C2", fg="white",
          font=("Arial", 12), width=20).pack(pady=25)

root.mainloop()