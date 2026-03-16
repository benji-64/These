#%% packages
import numpy as np
import pandas as pd
import scipy as sp
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import statsmodels.api as sm
import statsmodels.formula.api as smf

#%% Données
df = pd.read_excel("Code/base_antecedents.xlsx")
print(df.head())
print(df.shape)
print(df.columns)


#%% Regression

# Take the first 100 rows
df_subset = df.head(100)

# Build formula string dynamically from your column list
predictors = ['Powerless', 'Ignore', 'Injustice', 'Useless', 'Info_complex', 'Info_missing', 'Info_time',
              'Info_dest', 'Delay', 'Burden', 'Proce_complex', 'Expectation', 'Internet', 'Ended', 'Agent_pos',
              'Agent_neg', 'Blame_autrui']

formula = 'score_indignation ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df_subset,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())

#%%

formula = 'score_anxiete ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df_subset,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())


#%%


formula = 'score_positif ~ ' + ' + '.join(predictors)

# Beta regression via GLM with logit link (fractional logit)
model = smf.glm(
    formula=formula,
    data=df_subset,
    family=sm.families.Binomial(link=sm.families.links.Logit())  # capital L
).fit()

print(model.summary())
