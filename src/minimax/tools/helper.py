from joblib import load
from sklearn.tree import export_text

dt_oc = load("viper_trees/dt_oc.joblib")
dt_ac = load("viper_trees/dt_ac.joblib")
dt_ocac = load("viper_trees/dt_ocac.joblib")

print("DT_OC depth:", dt_oc.tree_.max_depth, "nodes:", dt_oc.tree_.node_count)
print("DT_AC depth:", dt_ac.tree_.max_depth, "nodes:", dt_ac.tree_.node_count)
print("DT_OC+AC depth:", dt_ocac.tree_.max_depth, "nodes:", dt_ocac.tree_.node_count)


# For OC, if you know the semantic ordering of OC features
feature_names_oc = [f"oc_f{i}" for i in range(dt_oc.n_features_in_)]

print(export_text(dt_oc, feature_names=feature_names_oc, max_depth=3))
