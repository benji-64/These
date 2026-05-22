library(glmmTMB)
library(performance)
library(parameters)



df <- read.csv("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/processed/df_mlm.csv")


null_revul <- glmmTMB(revul ~ 1 + (1 | typo), family = beta_family(), data = df)
null_conf  <- glmmTMB(conf  ~ 1 + (1 | typo), family = beta_family(), data = df)
null_disill <- glmmTMB(disill ~ 1 + (1 | typo), family = beta_family(), data = df)

icc(null_revul)
icc(null_conf)
icc(null_disill)


m1_revul <- glmmTMB(revul ~ Accessibilité + Information.Explication + 
                      Relation + Réactivité + Simplicité.Complexité +
                      (1 | typo), family = beta_family(), data = df)

m1_conf <- glmmTMB(conf ~ Accessibilité + Information.Explication + 
                     Relation + Réactivité + Simplicité.Complexité +
                     (1 | typo), family = beta_family(), data = df)

m1_disill <- glmmTMB(disill ~ Accessibilité + Information.Explication + 
                       Relation + Réactivité + Simplicité.Complexité +
                       (1 | typo), family = beta_family(), data = df)

summary(m1_revul)
summary(m1_conf)
summary(m1_disill)

cluster_key <- read.csv("/Users/blevy/Documents/Dauphine/Ecrits/Thèse/Code/data/processed/cluster_key.csv")
df <- merge(df, cluster_key[, c("typo", "cluster")], by = "typo", all.x = TRUE)
df$cluster <- as.factor(df$cluster)



m2_revul <- glmmTMB(revul ~ Accessibilité + Information.Explication + 
                      Relation + Réactivité + Simplicité.Complexité +
                      cluster +
                      (1 | typo), family = beta_family(), data = df)

m2_conf <- glmmTMB(conf ~ Accessibilité + Information.Explication + 
                     Relation + Réactivité + Simplicité.Complexité +
                     cluster +
                     (1 | typo), family = beta_family(), data = df)

m2_disill <- glmmTMB(disill ~ Accessibilité + Information.Explication + 
                       Relation + Réactivité + Simplicité.Complexité +
                       cluster +
                       (1 | typo), family = beta_family(), data = df)

AIC(null_revul, m1_revul, m2_revul)
AIC(null_conf, m1_conf, m2_conf)
AIC(null_disill, m1_disill, m2_disill)


m3_revul <- glmmTMB(revul ~ Accessibilité + Information.Explication +
                      Relation + Réactivité + Simplicité.Complexité +
                      cluster +
                      (1 + Réactivité | typo), 
                    family = beta_family(), data = df)

m3_conf <- glmmTMB(conf ~ Accessibilité + Information.Explication +
                     Relation + Réactivité + Simplicité.Complexité +
                     cluster +
                     (1 + Réactivité | typo), 
                   family = beta_family(), data = df)

m3_disill <- glmmTMB(disill ~ Accessibilité + Information.Explication +
                       Relation + Réactivité + Simplicité.Complexité +
                       cluster +
                       (1 + Réactivité | typo), 
                     family = beta_family(), data = df)

AIC(m2_revul, m3_revul)
AIC(m2_conf, m3_conf)
AIC(m2_disill, m3_disill)



df$Reactivite_neg <- as.numeric(df$Réactivité == "Négatif")

m3_revul <- glmmTMB(revul ~ Accessibilité + Information.Explication +
                      Relation + Réactivité + Simplicité.Complexité +
                      cluster +
                      (1 + Reactivite_neg | typo), 
                    family = beta_family(), data = df)

m3_conf <- glmmTMB(conf ~ Accessibilité + Information.Explication +
                     Relation + Réactivité + Simplicité.Complexité +
                     cluster +
                     (1 + Reactivite_neg | typo), 
                   family = beta_family(), data = df)

m3_disill <- glmmTMB(disill ~ Accessibilité + Information.Explication +
                       Relation + Réactivité + Simplicité.Complexité +
                       cluster +
                       (1 + Reactivite_neg | typo), 
                     family = beta_family(), data = df)

AIC(m2_revul, m3_revul)
AIC(m2_conf, m3_conf)
AIC(m2_disill, m3_disill)


m4_revul <- glmmTMB(revul ~ Accessibilité + Information.Explication +
                      Relation + Réactivité + Simplicité.Complexité +
                      Reactivite_neg * cluster +
                      (1 + Reactivite_neg | typo), 
                    family = beta_family(), data = df)

m4_conf <- glmmTMB(conf ~ Accessibilité + Information.Explication +
                     Relation + Réactivité + Simplicité.Complexité +
                     Reactivite_neg * cluster +
                     (1 + Reactivite_neg | typo), 
                   family = beta_family(), data = df)

m4_disill <- glmmTMB(disill ~ Accessibilité + Information.Explication +
                       Relation + Réactivité + Simplicité.Complexité +
                       Reactivite_neg * cluster +
                       (1 + Reactivite_neg | typo), 
                     family = beta_family(), data = df)

AIC(m3_revul, m4_revul)
AIC(m3_conf, m4_conf)
AIC(m3_disill, m4_disill)


summary(m3_revul)
summary(m3_conf)
summary(m3_disill)

# Variance components
VarCorr(m3_revul)
VarCorr(m3_conf)
VarCorr(m3_disill)

# R-squared marginal and conditional
r2(m3_revul)
r2(m3_conf)
r2(m3_disill)


m3_revul <- glmmTMB(revul ~ Accessibilité + Information.Explication +
                      Relation + Réactivité + Simplicité.Complexité +
                      Reactivite_neg + cluster +
                      (1 + Reactivite_neg | typo), 
                    family = beta_family(), data = df)

m3_conf <- glmmTMB(conf ~ Accessibilité + Information.Explication +
                     Relation + Réactivité + Simplicité.Complexité +
                     Reactivite_neg + cluster +
                     (1 + Reactivite_neg | typo), 
                   family = beta_family(), data = df)

m3_disill <- glmmTMB(disill ~ Accessibilité + Information.Explication +
                       Relation + Réactivité + Simplicité.Complexité +
                       Reactivite_neg + cluster +
                       (1 + Reactivite_neg | typo), 
                     family = beta_family(), data = df)

r2(m3_revul)
r2(m3_conf)
r2(m3_disill)