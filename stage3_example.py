"""
Stage 3 - Model Building & Baseline Evaluation
Example script demonstrating the use of traditional ML models for spam detection
"""

import pandas as pd
from model import Model

# Initialize model (no parameters needed now)
model = Model()

# Example 1: Using w1998 dataset
print("="*80)
print("EXAMPLE 1: w1998 Dataset")
print("="*80)
w1998_classification = pd.read_csv("_w1998.csv")
w1998_classification.dropna(inplace=True)
w1998_classification = w1998_classification.rename(columns={'spam': 'category', 'text': 'sentence'})

results_w1998 = model.train_evaluate(w1998_classification, text_column='sentence', label_column='category')

# Example 2: Using abdallah dataset
print("\n" + "="*80)
print("EXAMPLE 2: abdallah Dataset")
print("="*80)
abdallah_classification = pd.read_csv("abdallah.csv")
abdallah_classification.dropna(inplace=True)
abdallah_classification = abdallah_classification.rename(columns={'Category': 'category', 'Message': 'sentence'})

# Create a new model instance for the second dataset (to avoid TF-IDF mixing)
model2 = Model()
results_abdallah = model2.train_evaluate(abdallah_classification, text_column='sentence', label_column='category')

# Example 3: Using kucev dataset
print("\n" + "="*80)
print("EXAMPLE 3: kucev Dataset")
print("="*80)
kucev_classification = pd.read_csv("kucev.csv")
kucev_classification.drop(columns=["title"], inplace=True, errors='ignore')
kucev_classification.dropna(inplace=True)
kucev_classification = kucev_classification.rename(columns={'type': 'category', 'text': 'sentence'})

# Create a new model instance for the third dataset
model3 = Model()
results_kucev = model3.train_evaluate(kucev_classification, text_column='sentence', label_column='category')

