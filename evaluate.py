import torch

def count_active_units(model, dataloader, device, threshold=0.01):
    model.eval()
    all_mus = []

    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            mu, _ = model.encoder(x) # We only care about the means
            all_mus.append(mu.cpu())

    # Stack all means into one tensor [N, latent_dim] on CPU
    all_mus = torch.cat(all_mus, dim=0)

    # Calculate variance across the dataset for each latent dimension
    variances = torch.var(all_mus, dim=0)

    active_units = (variances > threshold).sum().item()

    return active_units, variances