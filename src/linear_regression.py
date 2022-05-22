import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model  import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics       import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

def demo_linear():
    print("=== Régression Linéaire ===")
    np.random.seed(42)
    X = np.random.rand(200, 1) * 10
    y = 3.5 * X.squeeze() + 7 + np.random.randn(200) * 2

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"  Coeff: {model.coef_[0]:.3f}  Intercept: {model.intercept_:.3f}")
    print(f"  MSE: {mean_squared_error(y_test, y_pred):.4f}")
    print(f"  R²:  {r2_score(y_test, y_pred):.4f}")

    plt.figure(figsize=(8,5))
    plt.scatter(X_test, y_test, alpha=.6, label='Réel')
    plt.plot(X_test, y_pred, 'r-', linewidth=2, label=f'Prédiction (R²={r2_score(y_test,y_pred):.3f})')
    plt.title("Régression Linéaire Simple"); plt.legend()
    plt.tight_layout(); plt.show()

def demo_polynomial():
    print("\n=== Régression Polynomiale ===")
    np.random.seed(0)
    X = np.sort(np.random.rand(100, 1) * 6 - 3, axis=0)
    y = np.sin(X.squeeze()) + np.random.randn(100) * 0.2

    for deg in [1, 3, 5]:
        poly = PolynomialFeatures(degree=deg)
        X_p  = poly.fit_transform(X)
        model= LinearRegression().fit(X_p, y)
        y_p  = model.predict(X_p)
        print(f"  Degré {deg}: R²={r2_score(y, y_p):.4f}  MSE={mean_squared_error(y, y_p):.4f}")

def demo_ridge_lasso():
    print("\n=== Ridge vs Lasso ===")
    np.random.seed(1)
    X = np.random.randn(100, 20)
    y = X[:, 0]*2 + X[:, 1]*(-1.5) + np.random.randn(100)*0.5

    for alpha in [0.01, 1.0, 10.0]:
        r = Ridge(alpha=alpha).fit(X, y)
        l = Lasso(alpha=alpha, max_iter=5000).fit(X, y)
        print(f"  alpha={alpha:>5}: Ridge R²={r2_score(y,r.predict(X)):.4f}  Lasso R²={r2_score(y,l.predict(X)):.4f}  Lasso non-zéro={np.sum(l.coef_!=0)}")

if __name__ == '__main__':
    demo_linear()
    demo_polynomial()
    demo_ridge_lasso()
