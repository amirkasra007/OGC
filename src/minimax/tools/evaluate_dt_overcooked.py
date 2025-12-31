import json
from pathlib import Path

import numpy as np
import jax

from joblib import load
from minimax.envs.overcooked_proc.overcooked_ued import UEDOvercooked
import inspect

def get_feature_vec(env, state, mode: str):
    """
    Return the correct feature vector for a given mode:
      - 'oc'    -> OC vector
      - 'ac'    -> AC vector
      - 'ocac'  -> OC+AC vector
    """
    if mode == "oc":
        return np.array(env.get_oc_vector(state), dtype=np.float32)
    elif mode == "ac":
        return np.array(env.get_ac_vector(state), dtype=np.float32)
    elif mode == "ocac":
        return np.array(env.get_ocac_vector(state), dtype=np.float32)
    else:
        raise ValueError(f"Unknown mode '{mode}', expected 'oc', 'ac', or 'ocac'.")



def run_dt_episode(env, clf, mode: str, rng_key, max_steps=None):
    """
    Run ONE episode with a given decision tree classifier (clf) and feature mode.

    Returns:
      total_reward: float
    """
    if max_steps is None:
        max_steps = 400  # or env.max_episode_steps() if available

    obs, state = env.reset_env(rng_key)
    done = False
    t = 0
    total_reward = 0.0

    while (not bool(done)) and (t < max_steps):
        # Build feature vector for this mode
        x = get_feature_vec(env, state, mode)  # shape [D]
        x_batch = x[None, :]                   # [1, D]

        action = int(clf.predict(x_batch)[0])

        rng_key, subkey = jax.random.split(rng_key)
        obs, next_state, reward, done, info = env.step_env(subkey, state, action)

        total_reward += float(reward)
        state = next_state
        t += 1

        if bool(done):
            break

    return total_reward


def evaluate_dt_policy(env, clf, mode: str, num_episodes=20, seed=0):
    """
    Evaluate a DT policy over multiple episodes.

    Returns:
      mean_return, std_return
    """
    returns = []
    rng_key = jax.random.PRNGKey(seed)

    for ep in range(num_episodes):
        rng_key, subkey = jax.random.split(rng_key)
        ep_ret = run_dt_episode(env, clf, mode, subkey)
        returns.append(ep_ret)
        print(f"[{mode}] Episode {ep}: return = {ep_ret:.2f}")

    returns = np.array(returns, dtype=np.float32)
    return float(returns.mean()), float(returns.std())



def main(meta_path, trees_dir, num_episodes=20):
    """
    Load DT_OC, DT_AC, DT_OCAC and evaluate each on Overcooked-UED.
    """
    trees_dir = Path(trees_dir)

    with open(meta_path, "r") as f:
        meta = json.load(f)

    cfg = meta["config"]
    env_args = cfg.get("env_args", {})
    env_kwargs = env_args  


    sig = inspect.signature(UEDOvercooked.__init__)
    allowed = set(sig.parameters.keys()) - {"self"}
    env_kwargs = {k: v for k, v in env_kwargs.items() if k in allowed}
    
    env = UEDOvercooked(**env_kwargs)

    dt_oc_path = trees_dir / "dt_oc.joblib"
    dt_ac_path = trees_dir / "dt_ac.joblib"
    dt_ocac_path = trees_dir / "dt_ocac.joblib"

    dt_oc = load(dt_oc_path)
    dt_ac = load(dt_ac_path)
    dt_ocac = load(dt_ocac_path)

    print("Loaded trees:")
    print("  ", dt_oc_path)
    print("  ", dt_ac_path)
    print("  ", dt_ocac_path)


    print("\nEvaluating DT_OC (OC features)...")
    mean_oc, std_oc = evaluate_dt_policy(env, dt_oc, mode="oc", num_episodes=num_episodes)
    print(f"DT_OC: mean return = {mean_oc:.2f}, std = {std_oc:.2f}")

    print("\nEvaluating DT_AC (AC features)...")
    mean_ac, std_ac = evaluate_dt_policy(env, dt_ac, mode="ac", num_episodes=num_episodes)
    print(f"DT_AC: mean return = {mean_ac:.2f}, std = {std_ac:.2f}")

    print("\nEvaluating DT_OCAC (OC+AC features)...")
    mean_ocac, std_ocac = evaluate_dt_policy(env, dt_ocac, mode="ocac", num_episodes=num_episodes)
    print(f"DT_OCAC: mean return = {mean_ocac:.2f}, std = {std_ocac:.2f}")

    print("\n Summary")
    print(f"DT_OC:    mean = {mean_oc:.2f},   std = {std_oc:.2f}")
    print(f"DT_AC:    mean = {mean_ac:.2f},   std = {std_ac:.2f}")
    print(f"DT_OC+AC: mean = {mean_ocac:.2f}, std = {std_ocac:.2f}")


if __name__ == "__main__":


    meta_path = "/home/aamini/ogc2/OGC/src/minimax/tools/meta.json"
    trees_dir = "viper_trees"

    main(meta_path=meta_path, trees_dir=trees_dir, num_episodes=20)
