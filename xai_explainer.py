import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import seaborn as sns
import os

class XAIExplainer:
    """A toolkit for generating explanations for machine learning models using SHAP and LIME."""

    def __init__(self, model, feature_names, class_names=None):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.shap_explainer = None
        self.lime_explainer = None

    def _validate_data(self, X):
        if not isinstance(X, (np.ndarray, pd.DataFrame)):
            raise TypeError("Input data X must be a NumPy array or Pandas DataFrame.")
        if X.shape[1] != len(self.feature_names):
            raise ValueError("Number of features in X does not match feature_names.")

    def initialize_shap(self, X_train):
        """Initializes the SHAP explainer with training data."""
        self._validate_data(X_train)
        self.shap_explainer = shap.TreeExplainer(self.model, X_train)
        print("SHAP explainer initialized.")

    def explain_shap(self, instance):
        """Generates SHAP explanations for a single instance."""
        if self.shap_explainer is None:
            raise RuntimeError("SHAP explainer not initialized. Call initialize_shap() first.")
        self._validate_data(instance.reshape(1, -1))
        shap_values = self.shap_explainer.shap_values(instance)
        return shap_values

    def plot_shap_summary(self, shap_values, X_data, plot_type='summary', save_path=None):
        """Generates and optionally saves SHAP summary plots."""
        if self.shap_explainer is None:
            raise RuntimeError("SHAP explainer not initialized. Call initialize_shap() first.")
        
        plt.figure(figsize=(10, 6))
        if plot_type == 'summary':
            shap.summary_plot(shap_values, X_data, feature_names=self.feature_names, show=False)
        elif plot_type == 'bar':
            shap.summary_plot(shap_values, X_data, feature_names=self.feature_names, plot_type='bar', show=False)
        else:
            raise ValueError("Invalid plot_type. Choose 'summary' or 'bar'.")
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            print(f"SHAP summary plot saved to {save_path}")
        else:
            plt.show()
        plt.close()

    def initialize_lime(self, X_train, training_data_stats=None):
        """Initializes the LIME explainer with training data and optionally statistics."""
        self._validate_data(X_train)
        if training_data_stats is None:
            # LIME needs statistics for numerical features
            training_data_stats = X_train.mean(axis=0), X_train.std(axis=0)

        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train.values, 
            feature_names=self.feature_names, 
            class_names=self.class_names, 
            mode='classification'
        )
        print("LIME explainer initialized.")

    def explain_lime(self, instance, num_features=10):
        """Generates LIME explanations for a single instance."""
        if self.lime_explainer is None:
            raise RuntimeError("LIME explainer not initialized. Call initialize_lime() first.")
        self._validate_data(instance.reshape(1, -1))
        explanation = self.lime_explainer.explain_instance(
            data_row=instance, 
            predict_fn=self.model.predict_proba, 
            num_features=num_features
        )
        return explanation

    def plot_lime_explanation(self, explanation, save_path=None):
        """Generates and optionally saves LIME explanation plots."""
        plt.figure(figsize=(10, 6))
        explanation.as_pyplot_figure()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            print(f"LIME explanation plot saved to {save_path}")
        else:
            plt.show()
        plt.close()

if __name__ == "__main__":
    # --- Example Usage ---
    # 1. Generate synthetic data
    np.random.seed(42)
    data = pd.DataFrame({
        'feature_A': np.random.rand(100) * 10,
        'feature_B': np.random.rand(100) * 5,
        'feature_C': np.random.rand(100) * 2,
        'feature_D': np.random.randint(0, 2, 100),
        'target': np.random.randint(0, 2, 100)
    })
    data['target'] = (data['feature_A'] + data['feature_B'] + data['feature_D'] * 5 > 10).astype(int)

    X = data[['feature_A', 'feature_B', 'feature_C', 'feature_D']]
    y = data['target']
    feature_names = X.columns.tolist()
    class_names = ['Class 0', 'Class 1']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Train a simple model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    # 3. Initialize and use XAIExplainer
    explainer = XAIExplainer(model, feature_names, class_names)

    # SHAP Explanation
    explainer.initialize_shap(X_train)
    sample_instance_shap = X_test.iloc[0].values
    shap_values_instance = explainer.explain_shap(sample_instance_shap)
    print("\nSHAP values for a sample instance:", shap_values_instance)
    explainer.plot_shap_summary(explainer.shap_explainer.shap_values(X_test), X_test, save_path="shap_summary_plot.png")
    explainer.plot_shap_summary(explainer.shap_explainer.shap_values(X_test), X_test, plot_type='bar', save_path="shap_bar_plot.png")

    # LIME Explanation
    explainer.initialize_lime(X_train, training_data_stats=(X_train.mean().values, X_train.std().values))
    sample_instance_lime = X_test.iloc[1].values
    lime_explanation = explainer.explain_lime(sample_instance_lime)
    print("\nLIME explanation for a sample instance:")
    for feature, weight in lime_explanation.as_list():
        print(f"  {feature}: {weight:.4f}")
    explainer.plot_lime_explanation(lime_explanation, save_path="lime_explanation_plot.png")

    print("\nExplanation generation complete. Check the generated PNG files.")
