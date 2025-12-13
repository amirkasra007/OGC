import os
import numpy as np
import jax
import jax.numpy as jnp

from pathlib import Path

from minimax.envs.overcooked_proc.overcooked_ued import UEDOvercooked, UEDEnvState


import json
import pickle
from minimax.models.registration import make  # check the exact import in your repo

def load_oracle_policy(checkpoint_path="/home/aamini/OGC/src/minimax/tools/checkpoint.pkl", meta_path="/home/aamini/OGC/src/minimax/tools/meta.json"):
    """
    Loading trained SoftMoE-DR-LSTM oracle from checkpoint.pkl and meta.json.

    Returns:
      - params:   Flax params PyTree
      - apply_fn: function (params, obs_batch) -> logits over actions
    """

    # 1) Load meta.json for model + env config
    with open(meta_path, "r") as f:
        meta = json.load(f)

    cfg = meta["config"]  # adjust if meta structure is slightly different

    env_name   = cfg["env_name"]
    model_name = cfg["student_model_name"]
    raw_model_args  = cfg["student_model_args"]


    model_args = {k: v for k, v in raw_model_args.items() if v is not None}

    model_def = make(env_name, model_name=model_name, **model_args)

    with open(checkpoint_path, "rb") as f:
        ckpt = pickle.load(f)

    print(type(ckpt))  # optional debug, you saw it's <class 'list'>
    
    params = None

    if isinstance(ckpt, dict):

        if "params" in ckpt:
            params = ckpt["params"]
        elif "student_params" in ckpt:
            params = ckpt["student_params"]
        elif "actor_params" in ckpt and "params" in ckpt["actor_params"]:
            params = ckpt["actor_params"]["params"]

    elif isinstance(ckpt, (list, tuple)):

        for elem in ckpt:
            if isinstance(elem, dict):
                if "actor_params" in elem and "params" in elem["actor_params"]:
                    params = elem["actor_params"]["params"]
                    break
                if "params" in elem:
                    params = elem["params"]
                    break
                if "student_params" in elem:
                    params = elem["student_params"]
                    break

    if params is None:
        raise RuntimeError(
            "Could not find policy params in checkpoint.\n"
            f"Checkpoint type: {type(ckpt)}\n"
            f"Checkpoint repr (truncated): {repr(ckpt)[:500]}"
        )


    def apply_fn(p, obs_batch):

        """
        obs_batch is a dict like:
          {
            'image':   [B, H, W, C_img],
            'objects': [B, H, W, C_obj],
            'time':    [B] or [B, 1], (optional)
            ...
          }
        """

        out = model_def.apply({"params": p}, obs_batch)

        if isinstance(out, dict) and "logits" in out:
            return out["logits"]
        
        elif isinstance(out, tuple) or isinstance(out, list):
            return out[0]
        
        else:
            return out

    return params, apply_fn



def run_episode_collect_all(env, params, apply_fn, rng_key, max_steps=None):
    """
    Running ONE episode of the oracle in UEDOvercooked and collecting:

      - OC state vectors
      - AC state vectors
      - OC+AC state vectors
      - oracle actions
      - VIPER-style weights (per timestep)

    Returns:
      S_oc  
      S_ac
      S_ocac
      A   
      W    
    """
    if max_steps is None:
        max_steps = 400  # or env.max_episode_steps()

    oc_list = []
    ac_list = []
    ocac_list = []
    act_list = []
    weight_list = []

    obs, state = env.reset_env(rng_key)

    done = False
    t = 0

    while (not bool(done)) and (t < max_steps):
        oc_vec = env.get_oc_vector(state)    
        ac_vec = env.get_ac_vector(state)      
        ocac_vec = env.get_ocac_vector(state)  

        oc_list.append(np.array(oc_vec, dtype=np.float32))
        ac_list.append(np.array(ac_vec, dtype=np.float32))
        ocac_list.append(np.array(ocac_vec, dtype=np.float32))

        obs_dict = env.get_obs(state, flatten_objects=False)
        obs_batch = {k: jnp.asarray(v)[None, ...] for k, v in obs_dict.items()}

        logits = apply_fn(params, obs_batch)  # [1, num_actions]
        logits = jnp.asarray(logits)
        action = int(jnp.argmax(logits, axis=-1)[0])
        act_list.append(action)

        #Compute VIPER-style weight for this state
        # log_probs: [1, A]
        log_probs = logits - jax.scipy.special.logsumexp(
            logits, axis=-1, keepdims=True
        )
        log_probs = log_probs[0]  # [A]
        log_pi_expert = log_probs[action]
        min_log = jnp.min(log_probs)
        w = float(log_pi_expert - min_log)  
        weight_list.append(w)

        rng_key, subkey = jax.random.split(rng_key)
        obs, next_state, reward, done, info = env.step_env(subkey, state, action)

        state = next_state
        t += 1

        if bool(done):
            break

    S_oc = np.stack(oc_list, axis=0)           # [T, D_oc]
    S_ac = np.stack(ac_list, axis=0)           
    S_ocac = np.stack(ocac_list, axis=0)       
    A = np.array(act_list, dtype=np.int32)     # [T]
    W = np.array(weight_list, dtype=np.float32)  

    return S_oc, S_ac, S_ocac, A, W


def collect_dataset_all(
    checkpoint_path,
    num_episodes=50,
    seed=0,
    out_dir="viper_data",
    env_kwargs=None,
):
    """
    Main entry: collect datasets of (state, action) pairs from the oracle in
    three different feature spaces:

        oc_obs.npy
        ac_obs.npy
        ocac_obs.npy

    Also saves actions.npy (shared labels).
    """
    if env_kwargs is None:
        env_kwargs = {}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = UEDOvercooked(**env_kwargs)

    params, apply_fn = load_oracle_policy(checkpoint_path)

    rng_key = jax.random.PRNGKey(seed)
    all_S_oc = []
    all_S_ac = []
    all_S_ocac = []
    all_A = []
    all_W = []

    for ep in range(num_episodes):
        rng_key, subkey = jax.random.split(rng_key)
        S_oc, S_ac, S_ocac, A, W = run_episode_collect_all(env, params, apply_fn, subkey)

        all_S_oc.append(S_oc)
        all_S_ac.append(S_ac)
        all_S_ocac.append(S_ocac)
        all_A.append(A)
        all_W.append(W)

        print(
            f"[collect_dataset_all] Episode {ep} collected {len(A)} steps "
            f"(OC dim={S_oc.shape[1]}, AC dim={S_ac.shape[1]}, OC+AC dim={S_ocac.shape[1]})."
        )

    S_oc = np.concatenate(all_S_oc, axis=0)      # [N, D_oc]
    S_ac = np.concatenate(all_S_ac, axis=0)      # [N, D_ac]
    S_ocac = np.concatenate(all_S_ocac, axis=0)  # [N, D_ocac]
    A = np.concatenate(all_A, axis=0)            # [N]
    W = np.concatenate(all_W, axis=0)            # [N]

    np.save(out_dir / "oc_obs.npy", S_oc)
    np.save(out_dir / "ac_obs.npy", S_ac)
    np.save(out_dir / "ocac_obs.npy", S_ocac)
    np.save(out_dir / "actions.npy", A)
    np.save(out_dir / "weights.npy", W)

    print(f"Saved OC observations to:   {out_dir / 'oc_obs.npy'}")
    print(f"Saved AC observations to:   {out_dir / 'ac_obs.npy'}")
    print(f"Saved OC+AC observations to:{out_dir / 'ocac_obs.npy'}")
    print(f"Saved actions to:           {out_dir / 'actions.npy'}")
    print(f"Saved weights to:            {out_dir / 'weights.npy'}")
    print(f"Total samples: {S_oc.shape[0]}")

#### (1, 3, 3, 26, 32) but got shape (3, 3, 3, 32) 

if __name__ == "__main__":

    checkpoint_path = "/home/aamini/OGC/src/minimax/tools/checkpoint.pkl"
    with open("/home/aamini/OGC/src/minimax/tools/meta.json", "r") as f:
        meta = json.load(f)

    cfg = meta["config"]
    env_args = cfg.get("env_args", {})
    env_kwargs = env_args  # if shape is directly usable by UEDOvercooked
    # env_kwargs = {
    #     "height": env_args["height"],
    #     "width": env_args["width"],
    #     "n_walls": env_args["n_walls"],
    #     "noise_dim": 16,
    #     "replace_wall_pos": env_args["replace_wall_pos"],
    #     "fixed_n_wall_steps": False,
    #     "first_wall_pos_sets_budget": False,
    #     "use_seq_actions": False,
    #     "normalize_obs": False,
    # }
    # with open(checkpoint_path, "rb") as f:
    #     ckpt = pickle.load(f)
    # print(type(ckpt))
    # print(isinstance(ckpt, list))
    # print(ckpt[1].keys())
    # print("asdasas", ckpt[1]["actor_params"].keys())
    # params = ckpt[1]["actor_params"]["params"]

    # env_kwargs = {
    #     "height": 6,
    #     "width": 9,
    #     "n_walls": 25,
    #     "noise_dim": 16,
    #     "replace_wall_pos": False,
    #     "fixed_n_wall_steps": False,
    #     "first_wall_pos_sets_budget": False,
    #     "use_seq_actions": False,
    #     "normalize_obs": False,
    # }

    collect_dataset_all(
        checkpoint_path=checkpoint_path,
        num_episodes=50,
        seed=0,
        out_dir="viper_data_oc",
        env_kwargs=env_kwargs,
    )
