import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model    import LogisticRegression
from sklearn.datasets        import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics         import classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing   import StandardScaler

def demo_logistic():
    print("=== Régression Logistique ===")
    data  = load_breast_cancer()
    X, y  = data.data, data.target

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, random_state=42)
    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_te   = scaler.transform(X_te)

    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X_tr, y_tr)

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    auc     = roc_auc_score(y_te, y_proba)

    print(classification_report(y_te, y_pred, target_names=data.target_names))
    print(f"AUC-ROC: {auc:.4f}")

    fpr, tpr, _ = roc_curve(y_te, y_proba)
    plt.figure(figsize=(7,5))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC={auc:.3f})')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('Courbe ROC')
    plt.legend(); plt.tight_layout(); plt.show()

if __name__ == '__main__':
    demo_logistic()
