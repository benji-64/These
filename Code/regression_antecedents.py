#%% packages
import numpy as np
import pandas as pd
import scipy as sp
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import LabelEncoder

#%% Données
df = pd.read_excel("Code/base_antecedents.xlsx")
print(df.head())
print(df.shape)
print(df.columns)

predictors = [ 'Powerless', 'Ignore', 'Injustice', 'Useless', 'Info_complex', 'Info_missing', 'Info_time',
              'Info_dest', 'Delay', 'Burden', 'Proce_complex', 'Expectation', 'Internet', 'Ended', 'Agent_pos',
              'Agent_neg', 'Blame_autrui']

use_col = ['score_positif', 'score_indignation', 'score_anxiete', 'score_deception', 'tag'] + predictors

df[predictors] = df[predictors].apply(pd.to_numeric, errors='coerce')

print(df[predictors].sum().sort_values())

#%% pretests
outcomes = ['score_positif', 'score_indignation', 'score_anxiete', 'score_deception']

# 1. Check outcome bounds
print(df[outcomes].describe())

# 2. Check for exact 0s and 1s
for col in outcomes:
    print(f"{col}: zeros={( df[col]==0).sum()}, ones={(df[col]==1).sum()}")

# 3. Check predictor correlations
sns.heatmap(df[predictors].corr(), annot=True, fmt='.2f')

# 4. Check VIFs
# (code above)

# 5. Check sample size per dummy
print(df[predictors].sum().sort_values())  # how many 1s per dummy

#%% fractional logit

foo = df
df = df.dropna(subset=predictors)
X = sm.add_constant(df[predictors])
results = {}

for outcome in outcomes:
    y = df[outcome]
    model = sm.GLM(
        y, X,
        family=sm.families.Binomial(link=sm.families.links.Logit())
    )
    results[outcome] = model.fit(cov_type='HC3')
    print(f"\n{'='*60}\n{outcome}\n{'='*60}")
    print(results[outcome].summary())


def compute_ames(result, X, predictors):
    y_hat = result.predict()
    dydx_factor = y_hat * (1 - y_hat)  # derivative of logistic function

    ames = {}
    for var in predictors:
        ames[var] = np.mean(dydx_factor * result.params[var])

    # Delta method standard errors
    se = {}
    for var in predictors:
        se[var] = np.mean(dydx_factor) * result.bse[var]

    df_ame = pd.DataFrame({'AME': ames, 'SE': se})
    df_ame['z'] = df_ame['AME'] / df_ame['SE']
    df_ame['p_value'] = 2 * (1 - sm.stats.stattools.stats.norm.cdf(abs(df_ame['z'])))
    df_ame['CI_low'] = df_ame['AME'] - 1.96 * df_ame['SE']
    df_ame['CI_high'] = df_ame['AME'] + 1.96 * df_ame['SE']
    return df_ame.sort_values('AME')


ames = {}
for outcome in outcomes:
    ames[outcome] = compute_ames(results[outcome], X, predictors)
    print(f"\n--- AMEs: {outcome} ---")
    print(ames[outcome].round(4))


for outcome in outcomes:
    r = results[outcome]
    pseudo_r2 = 1 - (r.llf / r.llnull)
    print(f"{outcome}: pseudo-R² = {pseudo_r2:.3f} | "
          f"Log-lik = {r.llf:.1f} | AIC = {r.aic:.1f}")

predictors_robust = [p for p in predictors if p != 'Info_dest']
X_robust = sm.add_constant(df[predictors_robust])

results_robust = {}
for outcome in outcomes:
    y = df[outcome]
    model = sm.GLM(
        y, X_robust,
        family=sm.families.Binomial(link=sm.families.links.Logit())
    )
    results_robust[outcome] = model.fit(cov_type='HC3')

# Compare coefficients for one outcome
outcome = 'score_indignation'
comparison = pd.DataFrame({
    'full_model':    results[outcome].params.drop('const'),
    'without_Info_dest': results_robust[outcome].params.drop('const')
}).dropna()
print(comparison.round(4))


# AME table: rows = predictors, columns = outcomes
ame_table = pd.DataFrame(
    {outcome: ames[outcome]['AME'] for outcome in outcomes}
)
print(ame_table.round(4))



#%% Regression indignation

# Take the first 100 rows
#df_subset = df.head(100)

# Build formula string dynamically from your column list


formula = 'score_indignation ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())


#%% Anxiety

formula = 'score_anxiete ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())


#%% Positif


formula = 'score_positif ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())


#%% Deception

formula = 'score_deception ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())

#%% one regression

df['tag'] = pd.Categorical(df['tag'], categories=['positif', 'anxiete', 'deception', 'indignation'])
df1 = df[use_col].dropna().copy()

#print(df1[predictors].std())


X = sm.add_constant(df1[predictors])
y = df1['tag']

model = sm.MNLogit(y, X).fit_regularized(alpha=0.01, L1_wt=0)
print(model.summary())