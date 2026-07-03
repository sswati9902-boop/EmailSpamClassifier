# Spam Email/SMS Classifier 📧

Python + Machine Learning project to detect spam messages.

##  Features
- Terminal version with live user input
- Tkinter GUI version
- Uses `TfidfVectorizer` + `LogisticRegression` 
- 97%+ accuracy on test data

##  Files in This Repo
| File | Description |
| --- | --- |
| `spam_classifier.py` | Terminal based classifier |
| `spam_gui.py` | GUI version using Tkinter |
| `spam.csv` | SMS Spam Collection dataset |
| `dataset_info.txt` | Info about the dataset |

## How to Run
1. Install libraries: 
   ```bash
   pip install pandas scikit-learn
   Run terminal version:python spam_classifier.py
   Run GUI Version: python spam_gui.py
   
   ## Dataset
   uses sms Spam Collection dataset from uci.