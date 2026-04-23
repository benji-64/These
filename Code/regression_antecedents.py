#%% packages
import numpy as np
import pandas as pd
import scipy as sp
import seaborn as sns
import matplotlib.pyplot as plt
from networkx.algorithms.tournament import score_sequence
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor
import stargazer
from stargazer.stargazer import Stargazer
from statsmodels.iolib.summary2 import summary_col


#%% Données
df = pd.read_excel("base_antecedents.xlsx", engine='openpyxl')
print(df.head())
print(df.shape)
print(df.columns)

# predictors = [ 'Powerless', 'Ignore', 'Injustice', 'Absurde', 'Info_complex', 'Info_missing', 'Info_time',
#               'Info_dest', 'Delay', 'Burden', 'Proce_complex', 'Expectation', 'Internet', 'Ended', 'Agent_pos',
#               'Agent_neg', 'Blame_autrui']

predictors = [ 'Powerless', 'Ignore', 'Injustice', 'Absurde', 'Info_complex', 'Info_missing',
              'Delay', 'Proce_complex', 'Expectation', 'Internet', 'Ended', 'Agent_pos',
              'Agent_neg', 'Blame_autrui']

use_col = ['score_positif', 'score_indignation', 'score_anxiete', 'score_deception', 'tag'] + predictors

df[predictors] = df[predictors].apply(pd.to_numeric, errors='coerce')

print(df[predictors].sum().sort_values())

#%% Vérif données

# Rows where Info_time=1 but Info_missing=0
violation_time = df[(df['Info_time'] == 1) & (df['Info_missing'] == 0)]
print(f"Info_time=1 but Info_missing=0: {len(violation_time)} rows")
print(violation_time.index.tolist())

# Rows where Info_dest=1 but Info_missing=0
violation_dest = df[(df['Info_dest'] == 1) & (df['Info_missing'] == 0)]
print(f"Info_dest=1 but Info_missing=0: {len(violation_dest)} rows")
print(violation_dest.index.tolist())

# Rows where Delay=1 but Burden=0
violation_delay = df[(df['Delay'] == 1) & (df['Burden'] == 0)]
print(f"Delay=1 but Burden=0: {len(violation_delay)} rows")
print(violation_delay.index.tolist())

# Rows where Proce_complex=1 but Burden=0
violation_proce = df[(df['Proce_complex'] == 1) & (df['Burden'] == 0)]
print(f"Proce_complex=1 but Burden=0: {len(violation_proce)} rows")
print(violation_proce.index.tolist())


X = df[predictors].assign(const=1)

vif_df = pd.DataFrame({
    'variable': predictors,
    'VIF': [variance_inflation_factor(X.values, i) for i in range(len(predictors))]
}).sort_values('VIF', ascending=False)

print(vif_df)
#%% Multicollinearity test

corr = df[predictors].corr()

# Deviation from identity matrix
deviation = corr - np.eye(len(predictors))

# Summary of off-diagonal correlations
off_diag = deviation.abs().values[np.triu_indices(len(predictors), k=1)]
print(f"Max off-diagonal correlation: {off_diag.max():.3f}")
print(f"Mean off-diagonal correlation: {off_diag.mean():.3f}")

# Flag pairs above a threshold
threshold = 0.3
high_corr = []
for i in range(len(predictors)):
    for j in range(i+1, len(predictors)):
        val = corr.iloc[i, j]
        if abs(val) > threshold:
            high_corr.append((predictors[i], predictors[j], round(val, 3)))

if high_corr:
    print(f"\nPairs with |r| > {threshold}:")
    for p1, p2, v in sorted(high_corr, key=lambda x: abs(x[2]), reverse=True):
        print(f"  {p1} — {p2}: {v}")
else:
    print(f"\nNo pairs exceed |r| > {threshold}")

det = np.linalg.det(corr)
print(f"Determinant of correlation matrix: {det:.6f}")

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

    table = summary_col(
        list(results.values()),
        stars=True,
        float_format="%.3f",
        model_names=outcomes
    )
    print(table.as_latex())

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

#%% export marginal effect into latex

# --- Configuration ---
outcomes_labels = {
    "positif":    "Positive",
    "indignation": "Indignation",
    "anxiete":    "Anxiety",
    "deception":  "Disappointment"
}

def get_stars(pval):
    if pval < 0.01: return "***"
    elif pval < 0.05: return "**"
    elif pval < 0.1: return "*"
    return ""

# --- Build rows: one per predictor ---
rows = []
for var in predictors:
    # AME row
    ame_row = {"Variable": var, "type": "ame"}
    se_row  = {"Variable": "",  "type": "se"}

    for outcome in outcomes:
        ame_df = ames[outcome]
        res    = results[outcome]

        ame  = ame_df.loc[var, "AME"]
        se   = ame_df.loc[var, "SE"]
        pval = res.pvalues[var]
        stars = get_stars(pval)

        ame_row[outcome] = f"{ame:.3f}{stars}"
        se_row[outcome]  = f"({se:.3f})"

    rows.append(ame_row)
    rows.append(se_row)

# --- Fit stats rows ---
fit_stats = ["pseudo_r2", "log_lik", "aic", "n"]
fit_labels = {
    "pseudo_r2": "Pseudo-$R^2$",
    "log_lik":   "Log-likelihood",
    "aic":       "AIC",
    "n":         "$N$"
}

fit_rows = {k: {"Variable": fit_labels[k], "type": "fit"} for k in fit_stats}
for outcome in outcomes:
    r = results[outcome]
    pseudo_r2 = 1 - (r.llf / r.llnull)
    fit_rows["pseudo_r2"][outcome] = f"{pseudo_r2:.3f}"
    fit_rows["log_lik"][outcome]   = f"{r.llf:.1f}"
    fit_rows["aic"][outcome]       = f"{r.aic:.1f}"
    fit_rows["n"][outcome]         = f"{int(r.nobs)}"

rows += list(fit_rows.values())

# --- Assemble DataFrame ---
df_out = pd.DataFrame(rows)
df_out = df_out.drop(columns="type")
df_out = df_out.fillna("")

# --- Generate LaTeX ---
col_labels = [""] + [outcomes_labels.get(o, o) for o in outcomes]
n_cols = len(outcomes)
col_format = "l" + "c" * n_cols

lines = []
lines.append(r"\begin{table}[htbp]")
lines.append(r"    \centering")
lines.append(r"    \caption{Average Marginal Effects — Fractional Logit}")
lines.append(r"    \label{tab:ame_results}")
lines.append(r"    \begin{threeparttable}")
lines.append(f"    \\begin{{tabular}}{{{col_format}}}")
lines.append(r"        \toprule")

# Header
header = " & ".join(col_labels) + r" \\"
lines.append(f"        {header}")
lines.append(r"        \midrule")

# Body
fit_labels_set = set(fit_labels.values())
first_fit = True
for _, row in df_out.iterrows():
    var = row["Variable"]

    # Add midrule before fit stats
    if var in fit_labels_set and first_fit:
        lines.append(r"        \midrule")
        first_fit = False

    cells = [var] + [row.get(o, "") for o in outcomes]
    line = " & ".join(cells) + r" \\"
    lines.append(f"        {line}")

lines.append(r"        \bottomrule")
lines.append(r"    \end{tabular}")
lines.append(r"    \begin{tablenotes}[flushleft]")
lines.append(r"        \small")
lines.append(r"        \item AMEs computed at observed values.")
lines.append(r"        \item HC3 robust standard errors in parentheses.")
lines.append(r"        \item * p<.1, ** p<.05, *** p<.01")
lines.append(r"    \end{tablenotes}")
lines.append(r"    \end{threeparttable}")
lines.append(r"\end{table}")

latex_output = "\n".join(lines)

# --- Export ---
with open("ame_results.tex", "w", encoding="utf-8") as f:
    f.write(latex_output)

print(latex_output)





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

#%% sample verification

#renaming score
df = df.rename(columns={
    'score_positif': 'score_sat',
    'score_indignation': 'score_revuls',
    'score_anxiete': 'score_conf',
    'score_deception': 'score_disill'
})


# Distribution of dimensional scores in the annotation sample
print("=== Annotation sample (N=399) ===")
print(df[['score_sat', 'score_revuls', 'score_conf', 'score_disill']].describe())

# Load the full corpus scores
df_full = pd.read_excel("emotionsfinal.xlsx", engine='openpyxl')
print("\n=== Full corpus (N=127,095) ===")

# Define dimensions based on your ESEM factor structure
# Note: Dissatisfaction excluded as per ESEM results
satisfaction_labels = ['Bonheur', 'Réjouissance', 'Plaisir', 'Gratitude', 'Enthousiasme', 'Tranquillité']
revulsion_labels = ['Colère', 'Indignation', 'Dépit', "Sentiment d'injustice", 'Dégoût']
confusion_labels = ['Angoisse', 'Anxiété', 'Inquiétude']
disillusion_labels = ['Déception', 'Regret']

# Calculate unweighted dimensional scores
df_full['score_sat'] = df_full[satisfaction_labels].mean(axis=1)
df_full['score_revuls'] = df_full[revulsion_labels].mean(axis=1)
df_full['score_conf'] = df_full[confusion_labels].mean(axis=1)
df_full['score_disill'] = df_full[disillusion_labels].mean(axis=1)

# Verify
print(df_full[['score_sat', 'score_revuls', 'score_conf', 'score_disill']].describe())

print(df_full[['score_sat', 'score_revuls', 'score_conf', 'score_disill']].describe())

# Compare means and standard deviations
scores = ['score_sat', 'score_revuls', 'score_conf', 'score_disill']
comparison = pd.DataFrame({
    'Sample mean': df[scores].mean(),
    'Full mean': df_full[scores].mean(),
    'Sample SD': df[scores].std(),
    'Full SD': df_full[scores].std(),
    'Mean difference': df[scores].mean() - df_full[scores].mean()
})
print("\n=== Comparison ===")
print(comparison)

# Also check the tag distribution if it corresponds to declared sentiment
print("\n=== Tag distribution in sample ===")
print(df['tag'].value_counts(normalize=True))