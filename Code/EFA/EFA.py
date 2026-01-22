#%% packages
import numpy as np
import pandas as pd
import scipy as sp
import factor_analyzer as fa
from factor_analyzer import FactorAnalyzer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

#%% Données
df = pd.read_excel("deberta.xlsx")
print(df.head())
print(df.shape)
print(df.columns)

cols = ['Acceptation', 'Affection', 'Amour',
       'Amusement', 'Angoisse', 'Anxiété', 'Appréhension', 'Appartenance',
       'Bonheur', 'Calme', 'Colère', 'Confusion', 'Déception', 'Dégoût',
       'Dépit', 'Désespoir', 'Désir', 'Détresse', 'Dignité', 'Doute',
       'Enthousiasme', 'Espérance', 'Espoir', 'Étonnement', 'Excitation',
       'Expression', 'Fierté', 'Frustration', 'Gratitude', 'Honte',
       'Humiliation', 'Indignation', 'Inquiétude', 'Insatisfaction',
       'Intensité', 'Joie', 'Maîtrise', 'Mépris', 'Optimisme', 'Peur',
       'Pessimisme', 'Plaisir', 'Regret', 'Réjouissance', 'Renoncement',
       'Respect', 'Revendication', 'Satisfaction', 'Soulagement', 'Surprise',
       'Tristesse']

# Standardization
foo = df[cols].copy()
df1 = pd.DataFrame(StandardScaler().fit_transform(foo), columns=cols, index=foo.index)

#%% Splitting the df

efa, cfa = train_test_split(
    df1,
    test_size=0.5,
    random_state=42,
    shuffle=True
)
print(efa.shape)
print(cfa.shape)

#%% Kaiser test
fa0 = FactorAnalyzer(rotation=None, method="minres")
fa0.fit(efa)

eigenvalues, _ = fa0.get_eigenvalues()

n_factors_kaiser = np.sum(eigenvalues > 1)

print("Eigenvalues:", eigenvalues.round(3))
print("Kaiser suggests:", n_factors_kaiser, "factors")

plt.plot(range(1, len(eigenvalues)+1), eigenvalues, marker="o")
plt.axhline(1, color="red", linestyle="--", label="Kaiser threshold")
plt.xlabel("Factor number")
plt.ylabel("Eigenvalue")
plt.title("Scree plot (Kaiser criterion)")
plt.legend()
plt.tight_layout()
plt.show()

#%% MAP test
R = np.corrcoef(efa, rowvar=False)

eigvals, eigvecs = np.linalg.eigh(R)

# sort descending
idx = np.argsort(eigvals)[::-1]
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]

def velicer_map(R, eigvals, eigvecs):
    p = R.shape[0]
    map_values = []

    for k in range(p):
        if k == 0:
            Rk = R
        else:
            # Reconstruct common variance
            Lk = eigvecs[:, :k] @ np.diag(np.sqrt(eigvals[:k]))
            Rk = R - Lk @ Lk.T

        # Compute partial correlations
        try:
            invRk = np.linalg.inv(Rk)
        except np.linalg.LinAlgError:
            map_values.append(np.nan)
            continue

        D = np.sqrt(np.outer(np.diag(invRk), np.diag(invRk)))
        P = -invRk / D
        np.fill_diagonal(P, 0)

        map_values.append(np.mean(P**2))

    return np.array(map_values)

map_values = velicer_map(R, eigvals, eigvecs)

k_map = np.nanargmin(map_values)
print("Velicer MAP suggests:", k_map, "factors")

import matplotlib.pyplot as plt

plt.plot(map_values, marker="o")
plt.axvline(k_map, linestyle="--", label=f"MAP min = {k_map}")
plt.xlabel("Number of components removed")
plt.ylabel("Average squared partial correlation")
plt.title("Velicer's MAP test (correct)")
plt.legend()
plt.tight_layout()
plt.show()

#%% Parallel test
## Depuis Stack overflow
def _HornParallelAnalysis(data, K=15, printEigenvalues=False):
    ################
    # Create a random matrix to match the dataset
    ################
    n, m = data.shape
    # Set the factor analysis parameters
    fa = FactorAnalyzer(n_factors=1, method='minres', rotation=None, use_smc=True)
    # Create arrays to store the values
    sumComponentEigens = np.empty(m)
    sumFactorEigens = np.empty(m)
    # Run the fit 'K' times over a random matrix
    for runNum in range(0, K):
        fa.fit(np.random.normal(size=(n, m)))
        sumComponentEigens = sumComponentEigens + fa.get_eigenvalues()[0]
        sumFactorEigens = sumFactorEigens + fa.get_eigenvalues()[1]
    # Average over the number of runs
    avgComponentEigens = sumComponentEigens / K
    avgFactorEigens = sumFactorEigens / K

    ################
    # Get the eigenvalues for the fit on supplied data
    ################
    fa.fit(data)
    dataEv = fa.get_eigenvalues()
    # Set up a scree plot
    plt.figure(figsize=(8, 6))

    ################
    ### Print results
    ################
    if printEigenvalues:
        print('Principal component eigenvalues for random matrix:\n', avgComponentEigens)
        print('Factor eigenvalues for random matrix:\n', avgFactorEigens)
        print('Principal component eigenvalues for data:\n', dataEv[0])
        print('Factor eigenvalues for data:\n', dataEv[1])
    # Find the suggested stopping points
    suggestedFactors = sum((dataEv[1] - avgFactorEigens) > 0)
    suggestedComponents = sum((dataEv[0] - avgComponentEigens) > 0)
    print('Parallel analysis suggests that the number of factors = ', suggestedFactors , ' and the number of components = ', suggestedComponents)


    ################
    ### Plot the eigenvalues against the number of variables
    ################
    # Line for eigenvalue 1
    plt.plot([0, m+1], [1, 1], 'k--', alpha=0.3)
    # For the random data - Components
    plt.plot(range(1, m+1), avgComponentEigens, 'b', label='PC - random', alpha=0.4)
    # For the Data - Components
    plt.scatter(range(1, m+1), dataEv[0], c='b', marker='o')
    plt.plot(range(1, m+1), dataEv[0], 'b', label='PC - data')
    # For the random data - Factors
    plt.plot(range(1, m+1), avgFactorEigens, 'g', label='FA - random', alpha=0.4)
    # For the Data - Factors
    plt.scatter(range(1, m+1), dataEv[1], c='g', marker='o')
    plt.plot(range(1, m+1), dataEv[1], 'g', label='FA - data')
    plt.title('Parallel Analysis Scree Plots', {'fontsize': 20})
    plt.xlabel('Factors/Components', {'fontsize': 15})
    plt.xticks(ticks=range(1, m+1), labels=range(1, m+1))
    plt.ylabel('Eigenvalue', {'fontsize': 15})
    plt.legend()
    plt.show();


_HornParallelAnalysis(efa, printEigenvalues=True)


## Depuis CHATGPT (resultats similaires)


def parallel_analysis(X, n_iter=500, percentile=95, random_state=42):
    """
    Horn's parallel analysis on a data matrix X (n x p).
    Returns:
      real_eigs: eigenvalues of the correlation matrix of X (descending)
      rand_eigs_pct: percentile eigenvalues from random normal data (descending)
      n_factors: number of factors/components to retain
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X)
    n, p = X.shape

    # Real data eigenvalues (correlation matrix)
    R = np.corrcoef(X, rowvar=False)
    real_eigs = np.linalg.eigvalsh(R)[::-1]

    # Random eigenvalues
    rand_eigs = np.empty((n_iter, p), dtype=float)
    for i in range(n_iter):
        Xr = rng.normal(size=(n, p))
        Rr = np.corrcoef(Xr, rowvar=False)
        rand_eigs[i] = np.linalg.eigvalsh(Rr)[::-1]

    rand_eigs_pct = np.percentile(rand_eigs, percentile, axis=0)

    # Retain where real > random percentile
    n_factors = int(np.sum(real_eigs > rand_eigs_pct))

    return real_eigs, rand_eigs_pct, n_factors


# ---- Run it on your EFA split (numeric-only, no NaNs) ----
X = efa.dropna().values
real_eigs, rand_eigs_95, n_pa = parallel_analysis(X, n_iter=500, percentile=95, random_state=42)

print("Parallel analysis suggests:", n_pa, "factors")
print("Real eigenvalues (first 15):", np.round(real_eigs[:15], 3))
print("Random 95th (first 15):     ", np.round(rand_eigs_95[:15], 3))

# ---- Plot ----
plt.plot(range(1, len(real_eigs)+1), real_eigs, marker="o", label="Real data")
plt.plot(range(1, len(rand_eigs_95)+1), rand_eigs_95, marker="o", label="Random (95th pct)")
plt.xlabel("Component / factor number")
plt.ylabel("Eigenvalue")
plt.title("Parallel analysis (Horn)")
plt.legend()
plt.tight_layout()
plt.show()

#%% EFA avec 4 et 5 facteurs

fa4 = FactorAnalyzer(n_factors=4, rotation="oblimin", method="minres")
fa4.fit(efa)

loadings4 = pd.DataFrame(
    fa4.loadings_,
    index=efa.columns,
    columns=[f"F{i}" for i in range(1, 5)]
)

loadings4.sort_values("F1", ascending=False).round(3)

for f in loadings4.columns:
    print("\n", f)
    print(loadings4[f].abs().sort_values(ascending=False).head(10))

ss_loadings, prop_var, cum_var = fa4.get_factor_variance()

var_df = pd.DataFrame(
    {"SS_loadings": ss_loadings, "PropVar": prop_var, "CumVar": cum_var},
    index=[f"F{i}" for i in range(1, 5)]
)

var_df.round(3)

fa4.phi_