import torch

def count_active_units(model, dataloader, device, threshold=0.01):
    model.eval()
    all_mus = []

    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            mu, _ = model.encoder(x) # We only care about the means
            #all_mus.append(mu.cpu())
            all_mus.append(mu.to(device))

    # Stack all means into one giant tensor [N, latent_dim]
    all_mus = torch.cat(all_mus, dim=0)

    # Calculate variance for each dimension across the dataset
    variances = torch.var(all_mus, dim=0)

    # Active units are those where the variance is above our threshold
    active_units = (variances > threshold).sum().item()

    return active_units, variances