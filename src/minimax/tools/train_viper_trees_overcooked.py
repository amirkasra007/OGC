import json
import pickle
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from sklearn.tree import DecisionTreeClassifier
from joblib import dump

# Adjust this import to your actual path:
# We reuse the SAME load_oracle_policy you wrote for Step 3/4.
from minimax.tools.collect_overcooked_viper_data import load_oracle_policy



def compute_viper_weights_oc(weights_array):
    """
    Compute VIPER-style importance weights for each state, using OC+AC and the oracle.

    oc_obs:   np array [N, D_oc]   (OC features)
    actions:  np array [N]         (oracle actions)
    params, apply_fn: oracle model
    Post-process raw weights if needed.
    Currently just ensures non-negative and optional normalization.

    Returns:
      weights: np array [N], >= 0
    """
    w = weights_array.astype(np.float32)
    w = np.maximum(w, 0.0)
    if w.max() > 0:
        w = w / w.max()
    return w

    # idx = 0
    # while idx < N:
    #     j = min(idx + batch_size, N)
    #     batch = jnp.asarray(oc_obs[idx:j])   # [B, D_oc]

    #     logits = apply_fn(params, batch)     # [B, num_actions]
    #     # logits -> log-probs
    #     log_probs = logits - jax.scipy.special.logsumexp(logits, axis=-1, keepdims=True)  # [B, A]

    #     # gather expert-action log-probs
    #     a_batch = jnp.asarray(actions[idx:j])
    #     log_pi_expert = log_probs[jnp.arange(log_probs.shape[0]), a_batch]  # [B]

    #     # "disagreement" style weight: log_pi_expert - min_a log_pi(a|s)
    #     min_log = jnp.min(log_probs, axis=-1)   # [B]
    #     w_batch = log_pi_expert - min_log       # [B]

    #     weights[idx:j] = np.array(w_batch, dtype=np.float32)
    #     idx = j

    # # Ensure non-negative
    # weights = np.maximum(weights, 0.0)
    # # Optional: normalize (not strictly necessary)
    # if weights.max() > 0:
    #     weights = weights / weights.max()

    # return weights





def train_dt_for_mode(X, y, sample_weight, max_depth=7, random_state=0):
    """
    Train a single DecisionTreeClassifier with VIPER-style weights.
    """
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    clf.fit(X, y, sample_weight=sample_weight)
    acc = clf.score(X, y, sample_weight=sample_weight)
    return clf, acc




def main(
    checkpoint_path,
    meta_path,
    data_dir,
    out_dir="viper_trees",
    max_depth=7,
):
    """
    Train three DTs:

      DT_OC     on oc_obs.npy
      DT_AC     on ac_obs.npy
      DT_OCAC   on ocac_obs.npy

    All are weighted using VIPER-style weights computed from the oracle on OC.
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oc_obs = np.load(data_dir / "oc_obs.npy")     # [N, D_oc]
    ac_obs = np.load(data_dir / "ac_obs.npy")     # [N, D_ac]
    ocac_obs = np.load(data_dir / "ocac_obs.npy") # [N, D_ocac]
    actions = np.load(data_dir / "actions.npy")   # [N]
    weights_raw = np.load(data_dir / "weights.npy")  # [N]

    print(f"Loaded oc_obs:   {oc_obs.shape}")
    print(f"Loaded ac_obs:   {ac_obs.shape}")
    print(f"Loaded ocac_obs: {ocac_obs.shape}")
    print(f"Loaded actions:  {actions.shape}")



    # Compute VIPER weights from OC
    weights = compute_viper_weights_oc(weights_raw)
    print(f"Weights stats: min={weights.min():.4f}, " f"max={weights.max():.4f}, mean={weights.mean():.4f}")
    
    # Train DT_OC
    print("\nTraining DT_OC (OC features)...")
    dt_oc, acc_oc = train_dt_for_mode(oc_obs, actions, weights, max_depth=max_depth)
    print(f"DT_OC weighted training accuracy: {acc_oc * 100:.2f}%")
    dump(dt_oc, out_dir / "dt_oc.joblib")
    print(f"Saved DT_OC to {out_dir / 'dt_oc.joblib'}")

    # Train DT_AC
    print("\nTraining DT_AC (AC features)...")
    dt_ac, acc_ac = train_dt_for_mode(ac_obs, actions, weights, max_depth=max_depth)
    print(f"DT_AC weighted training accuracy: {acc_ac * 100:.2f}%")
    dump(dt_ac, out_dir / "dt_ac.joblib")
    print(f"Saved DT_AC to {out_dir / 'dt_ac.joblib'}")

    # Train DT_OCAC
    print("\nTraining DT_OCAC (OC+AC features)...")
    dt_ocac, acc_ocac = train_dt_for_mode(ocac_obs, actions, weights, max_depth=max_depth)
    print(f"DT_OCAC weighted training accuracy: {acc_ocac * 100:.2f}%")
    dump(dt_ocac, out_dir / "dt_ocac.joblib")
    print(f"Saved DT_OCAC to {out_dir / 'dt_ocac.joblib'}")

    print("\nDone. Three trees trained and saved in:", out_dir)


if __name__ == "__main__":


    checkpoint_path = "checkpoint.pkl" 
    meta_path = "meta.json"     
    data_dir = "viper_data_oc"              

    main(
        checkpoint_path=checkpoint_path,
        meta_path=meta_path,
        data_dir=data_dir,
        out_dir="viper_trees",
        max_depth=7,
    )