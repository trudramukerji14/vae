import torch
from tqdm import tqdm
from model import VAE, Encoder, Decoder, ModernEncoder, ModernDecoder

def train_one_epoch(model, optimizer, dataloader, device, beta):
      model.train()
      train_total_loss, train_recon_loss, train_kl_loss = 0.0, 0.0, 0.0
      for X, _ in dataloader: #no labels needed
        X = X.to(device)

        # Forward pass - your VAE returns (total_loss, recon_loss, kl_loss)
        _, recon_loss, kl_loss = model(X) #not using total loss due to annealing 
        total_loss = recon_loss + beta*kl_loss

        train_total_loss += total_loss.item()
        train_recon_loss += recon_loss.item()
        train_kl_loss += kl_loss.item()

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

      #Average losses
      train_total_loss /= len(dataloader)
      train_recon_loss /= len(dataloader)
      train_kl_loss /= len(dataloader)

      return train_total_loss, train_recon_loss, train_kl_loss


def val_one_epoch(model, dataloader, device):
    model.eval()
    val_total_loss, val_recon_loss, val_kl_loss = 0.0, 0.0, 0.0

    with torch.inference_mode():
        for X, _ in dataloader:
            X = X.to(device)
            total_loss, recon_loss, kl_loss = model(X)

            val_total_loss += total_loss.item()
            val_recon_loss += recon_loss.item()
            val_kl_loss += kl_loss.item()

    val_total_loss /= len(dataloader)
    val_recon_loss /= len(dataloader)
    val_kl_loss /= len(dataloader)

    return val_total_loss, val_recon_loss, val_kl_loss


def train_vae_experiment(latent_dim, train_dataloader, val_dataloader, device,
                        epochs=20, lr=1e-3, seed=42, use_modern=False, use_annealing=False):
    """
    Train VAE with given latent dimension and return results
    """
    if use_modern:
        encoder = ModernEncoder
        decoder = ModernDecoder
    else:
        encoder = Encoder
        decoder = Decoder

    # Initialize model and optimizer
    model = VAE(latent_dim=latent_dim, encoder=encoder, decoder=decoder, num_samples=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Storage for results
    sample_history = {}
    train_total_losses = []
    train_recon_losses = []
    train_kl_losses = []
    val_total_losses = []
    val_recon_losses = []
    val_kl_losses = []

    print(f"Training VAE with latent_dim={latent_dim}")

    for epoch in tqdm(range(epochs), desc=f"Latent {latent_dim}"):
      #Training loop
      beta = min(1.0, epoch / 10.0) if use_annealing else 1.0
      train_total_loss, train_recon_loss, train_kl_loss = train_one_epoch(model, optimizer, train_dataloader, device, beta)

      #Validation loop
      val_total_loss, val_recon_loss, val_kl_loss = val_one_epoch(model, val_dataloader, device)

      #logging for plots
      train_total_losses.append(train_total_loss)
      train_recon_losses.append(train_recon_loss)
      train_kl_losses.append(train_kl_loss)
      val_total_losses.append(val_total_loss)
      val_recon_losses.append(val_recon_loss)
      val_kl_losses.append(val_kl_loss)

      #Cache Generated Samples:
      if epoch % 2 == 0 or epoch == (epochs-1):
        model.eval()
        with torch.inference_mode():
          # Generate samples and store them
          samples = model.generate(5, device)
          samples = samples.view(5, 28, 28).cpu()
          sample_history[epoch] = samples


      # Print progress
      if epoch % 5 == 0:
          print(f"Epoch {epoch}: Total={train_total_loss:.2f}, Recon={train_recon_loss:.2f}, KL={train_kl_loss:.2f}")

    # Return results in your format
    results = {
        'config': {
            'latent_dim': latent_dim,
            'epochs': epochs,
            'seed': seed,
            'lr': lr
        },
        'sample_history': sample_history,
        'losses': {
            'train_total': train_total_losses,
            'train_recon': train_recon_losses,
            'train_kl': train_kl_losses,
            'val_total': val_total_losses,
            'val_recon': val_recon_losses,
            'val_kl': val_kl_losses
        }
    }

    return results, model