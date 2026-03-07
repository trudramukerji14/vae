import torch
import os
import pickle

from data import get_dataloaders
from train import train_vae_experiment
from evaluate import count_active_units

experiments = [
    # Two-Digit Experiments
    #LeNet5 Encoder/Decoder
    {"data": "mnist2", "dim": 1,  "modern": False, "anneal": False},
    {"data": "mnist2", "dim": 20, "modern": False,  "anneal": False},
    {"data": "mnist2", "dim": 20, "modern": False,  "anneal": True},
    #Modernized Encoder/Decoder
    #{"data": "mnist2", "dim": 1,  "modern": True, "anneal": False},
    #{"data": "mnist2", "dim": 20, "modern": True,  "anneal": False},
    #{"data": "mnist2", "dim": 20, "modern": True,  "anneal": True},

    # Ten-Digit Experiments
    #LeNet5 Encoder/Decoder
    {"data": "mnist10", "dim": 5,  "modern": False, "anneal": False},
    {"data": "mnist10", "dim": 20, "modern": False,  "anneal": False},
    {"data": "mnist10", "dim": 20, "modern": False,  "anneal": True},
    #Modernized Encoder/Decoder
    #{"data": "mnist10", "dim": 5,  "modern": True, "anneal": False},
    #{"data": "mnist10", "dim": 20, "modern": True,  "anneal": False},
    #{"data": "mnist10", "dim": 20, "modern": True,  "anneal": True},
]


def run_experiments():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Ensure directories exist before the loop starts
    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/data", exist_ok=True)
    all_results = {}

    train_loader_2d, val_loader_2d, _, train_loader_all, val_loader_all, _ = get_dataloaders()
    
    # Helper dictionary to map string names to loader objects
    loader_map = {
        "mnist2":  (train_loader_2d, val_loader_2d),
        "mnist10": (train_loader_all, val_loader_all)
    }

    for exp in experiments:
        torch.manual_seed(42)
        dataset, d, mod, ann = exp["data"], exp["dim"], exp["modern"], exp["anneal"]
        t_loader, v_loader = loader_map[dataset]

        results, model = train_vae_experiment(
            latent_dim=d,
            train_dataloader=t_loader,
            val_dataloader=v_loader,
            device=device,
            epochs=20,
            use_modern=mod,
            use_annealing=ann
        )
        active_count, variances = count_active_units(model, v_loader, device)
        results['active_counts'] = active_count
        results['latent_variances'] = variances.numpy()

        suffix = f"{'modern' if mod else 'legacy'}_{'anneal' if ann else 'no_anneal'}"
        run_id = f"{dataset}_d{d}_{suffix}"

        torch.save(model.state_dict(), f"results/models/{run_id}.pth")
        with open(f"results/data/{run_id}.pkl", 'wb') as f:
            pickle.dump(results, f)

        # use run_id as key to prevent e.g. 'd20_legacy' overwriting 'd20_modern'
        all_results[run_id] = results

        print(f"Completed: {run_id}")

    print("All experiments are finished and saved!")

if __name__ == '__main__':
    run_experiments()