import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

class Model:
    def __init__(self):
        """
        Initialize the Model class with traditional ML algorithms for spam detection.
        """
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Multinomial Naive Bayes': MultinomialNB(),
            'Support Vector Machine': SVC(kernel='linear', random_state=42, probability=True)
        }
        self.tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.results = {}
        
    def preprocess_labels(self, df, label_column='category'):
        """
        Convert labels to binary format (0/1).
        Supports multiple label formats: spam/ham, 0/1, etc.
        """
        # Get unique labels
        unique_labels = df[label_column].unique()
        
        # Handle different label formats
        if set(unique_labels).issubset({'spam', 'ham'}):
            df['label'] = df[label_column].map({'ham': 0, 'spam': 1})
        elif set(unique_labels).issubset({0, 1}):
            df['label'] = df[label_column]
        elif set(unique_labels).issubset({'not spam', 'spam'}):
            df['label'] = df[label_column].map({'not spam': 0, 'spam': 1})
        else:
            # Generic mapping: assume first is ham (0), second is spam (1)
            label_map = {label: idx for idx, label in enumerate(sorted(unique_labels))}
            df['label'] = df[label_column].map(label_map)
        
        return df
    
    def train_evaluate(self, df, text_column='sentence', label_column='category'):
        """
        Train and evaluate models using Stratified K-Fold Cross Validation and train-test split.
        
        Parameters:
        - df: DataFrame with text and label columns
        - text_column: Name of the column containing email text
        - label_column: Name of the column containing labels
        """
        # Preprocess data
        df = df.copy()
        df.dropna(subset=[text_column, label_column], inplace=True)
        df = self.preprocess_labels(df, label_column)
        
        print(f"Dataset size: {len(df)} rows")
        print(f"Label distribution:\n{df['label'].value_counts()}\n")
        
        X = df[text_column].astype(str).values
        y = df['label'].values
        
        # TF-IDF Vectorization
        print("Performing TF-IDF vectorization...")
        X_tfidf = self.tfidf_vectorizer.fit_transform(X)
        print(f"TF-IDF features shape: {X_tfidf.shape}\n")
        
        # 80-20 Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print("="*80)
        print("STRATIFIED K-FOLD CROSS VALIDATION (5 folds) - TRAINING RESULTS")
        print("="*80)
        
        # Stratified K-Fold Cross Validation (5 folds)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        cv_results = {name: {'accuracies': [], 'precisions': [], 'recalls': [], 'f1_scores': []} 
                     for name in self.models.keys()}
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
            X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
            y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]
            
            for model_name, model in self.models.items():
                # Train model
                model.fit(X_fold_train, y_fold_train)
                
                # Predictions
                y_pred = model.predict(X_fold_val)
                
                # Metrics
                acc = accuracy_score(y_fold_val, y_pred)
                prec = precision_score(y_fold_val, y_pred, average='binary', zero_division=0)
                rec = recall_score(y_fold_val, y_pred, average='binary', zero_division=0)
                f1 = f1_score(y_fold_val, y_pred, average='binary', zero_division=0)
                
                cv_results[model_name]['accuracies'].append(acc)
                cv_results[model_name]['precisions'].append(prec)
                cv_results[model_name]['recalls'].append(rec)
                cv_results[model_name]['f1_scores'].append(f1)
        
        # Print Training Results (Cross-Validation)
        training_results = {}
        print("\nTraining Results (Mean ± SD across 5 folds):\n")
        for model_name in self.models.keys():
            acc_mean = np.mean(cv_results[model_name]['accuracies'])
            acc_std = np.std(cv_results[model_name]['accuracies'])
            prec_mean = np.mean(cv_results[model_name]['precisions'])
            rec_mean = np.mean(cv_results[model_name]['recalls'])
            f1_mean = np.mean(cv_results[model_name]['f1_scores'])
            
            training_results[model_name] = {
                'accuracy': (acc_mean, acc_std),
                'precision': prec_mean,
                'recall': rec_mean,
                'f1': f1_mean
            }
            
            print(f"{model_name}:")
            print(f"  Accuracy: {acc_mean:.2f} ± {acc_std:.2f}")
            print(f"  Precision: {prec_mean:.2f}")
            print(f"  Recall: {rec_mean:.2f}")
            print(f"  F1-Score: {f1_mean:.2f}\n")
        
        # Train final models on full training set and evaluate on test set
        print("="*80)
        print("TEST SET EVALUATION RESULTS")
        print("="*80)
        
        test_results = {}
        for model_name, model in self.models.items():
            # Train on full training set
            model.fit(X_train, y_train)
            
            # Predictions on test set
            y_pred_test = model.predict(X_test)
            
            # Get probability predictions for AUC
            if hasattr(model, 'predict_proba'):
                y_proba_test = model.predict_proba(X_test)[:, 1]
            else:
                y_proba_test = model.decision_function(X_test)
                # Normalize decision function to [0,1] for AUC
                y_proba_test = (y_proba_test - y_proba_test.min()) / (y_proba_test.max() - y_proba_test.min())
            
            # Metrics on test set
            acc_test = accuracy_score(y_test, y_pred_test)
            prec_test = precision_score(y_test, y_pred_test, average='binary', zero_division=0)
            rec_test = recall_score(y_test, y_pred_test, average='binary', zero_division=0)
            f1_test = f1_score(y_test, y_pred_test, average='binary', zero_division=0)
            
            try:
                auc_test = roc_auc_score(y_test, y_proba_test)
            except:
                auc_test = 0.0
            
            test_results[model_name] = {
                'accuracy': acc_test,
                'precision': prec_test,
                'recall': rec_test,
                'f1': f1_test,
                'auc': auc_test
            }
            
            print(f"\n{model_name}:")
            print(f"  Accuracy: {acc_test:.2f}")
            print(f"  Precision: {prec_test:.2f}")
            print(f"  Recall: {rec_test:.2f}")
            print(f"  F1-Score: {f1_test:.2f}")
            print(f"  AUC: {auc_test:.2f}")
        
        # Calculate AUC for training set (on final model)
        print("\n" + "="*80)
        print("TRAINING SET FINAL MODEL EVALUATION (for AUC calculation)")
        print("="*80)
        
        for model_name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                y_proba_train = model.predict_proba(X_train)[:, 1]
            else:
                y_proba_train = model.decision_function(X_train)
                y_proba_train = (y_proba_train - y_proba_train.min()) / (y_proba_train.max() - y_proba_train.min())
            
            y_pred_train = model.predict(X_train)
            acc_train = accuracy_score(y_train, y_pred_train)
            prec_train = precision_score(y_train, y_pred_train, average='binary', zero_division=0)
            rec_train = recall_score(y_train, y_pred_train, average='binary', zero_division=0)
            f1_train = f1_score(y_train, y_pred_train, average='binary', zero_division=0)
            
            try:
                auc_train = roc_auc_score(y_train, y_proba_train)
            except:
                auc_train = 0.0
            
            training_results[model_name]['auc'] = auc_train
            
            print(f"\n{model_name}:")
            print(f"  Accuracy: {acc_train:.2f}")
            print(f"  Precision: {prec_train:.2f}")
            print(f"  Recall: {rec_train:.2f}")
            print(f"  F1-Score: {f1_train:.2f}")
            print(f"  AUC: {auc_train:.2f}")
        
        self.results = {
            'training': training_results,
            'testing': test_results
        }
        
        return self.results

