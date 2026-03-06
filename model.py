import torch
import torch.nn as nn
import torchvision
import torchvision.datasets as datasets
import torch.nn.functional as F

class Encoder(nn.Module):
  def __init__(self, latent_dim):
    super().__init__()
    self.latent_dim = latent_dim

    #LeNet5 feature map
    self.features = nn.Sequential(
        nn.Conv2d(1, 6, 5, 1, 2),
        nn.Sigmoid(),
        nn.AvgPool2d(2,2),
        nn.Conv2d(6, 16, 5, 1),
        nn.Sigmoid(),
        nn.AvgPool2d(2, 2)
    )

    #Feed forward part
    self.fc = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16*5*5, 120),
        nn.Sigmoid(),
    )

    #Separate heads for mu and log_var
    self.fc_mu = nn.Linear(120, latent_dim)
    self.fc_log_var = nn.Linear(120, latent_dim)

  def forward(self, x):
    x = self.features(x)
    x = self.fc(x)
    mu = self.fc_mu(x)
    log_var = self.fc_log_var(x)
    return mu, log_var


class Decoder(nn.Module):
  def __init__(self, latent_dim):
    super().__init__()

    self.fc = nn.Linear(latent_dim, 16*5*5)
    self.deconv = nn.Sequential(
        nn.ConvTranspose2d(16, 6, kernel_size=5, stride=1),
        nn.Sigmoid(),
        nn.ConvTranspose2d(6, 1, kernel_size=4, stride=3, padding=0),
        nn.Sigmoid(),
    )

  def forward(self, x):
    x = self.fc(x) # x: (batch_size, latent_dim) -> (batch_size, 400)
    x = x.view(-1, 16, 5, 5)  # reshape to (batch_size, 16, 5, 5)
    x = self.deconv(x)
    return x


class ModernEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), # 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 7x7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_log_var = nn.Linear(256, latent_dim)

    def forward(self, x):
        x = self.features(x)
        return self.fc_mu(x), self.fc_log_var(x)

class ModernDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 64 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), # 14x14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1), # 28x28
            nn.Sigmoid() # Keeps pixels between 0 and 1
        )

    def forward(self, x):
        return self.deconv(self.fc(x))

class VAE(nn.Module):
  def __init__(self, latent_dim, encoder, decoder, num_samples = 1):
    super().__init__()
    self.encoder = encoder(latent_dim)
    self.decoder = decoder(latent_dim)
    self.num_samples = num_samples
    self.latent_dim = latent_dim

  def reparameterize(self, mu, log_var):
    std = torch.exp(0.5 * log_var) #get standard deviation from log variance
    eps = torch.randn_like(std) #sample noise
    return mu + eps*std

  def kl_divergence(self, mu, log_var):
    return 0.5 * torch.sum(torch.exp(log_var) + mu.pow(2) - 1 - log_var, dim=1)


  def forward(self, x):
    #Encode
    mu, log_var = self.encoder(x)

    #Sample and compute loss
    total_loss = 0
    for _ in range(self.num_samples):
      z = self.reparameterize(mu, log_var)
      recon_x = self.decoder(z)
      #compute total loss
      total_loss += F.mse_loss(recon_x, x, reduction='sum')

    avg_recon_loss =  total_loss / self.num_samples

    # KL only computed once (same mu, log_var for all samples)
    kl_loss = self.kl_divergence(mu, log_var).sum()

    return avg_recon_loss + kl_loss, avg_recon_loss, kl_loss

  def generate(self, num_samples=16, device='cpu'):
    """Generate new samples by sampling from prior N(0,I)"""
    self.eval()
    with torch.no_grad():
        # Sample random points from latent space
        z = torch.randn(num_samples, self.latent_dim).to(device)
        # Decode to images
        generated_images = self.decoder(z)
    return generated_images

  def reconstruct(self, x):
      """Reconstruct input images (to see how well VAE learned)"""
      self.eval()
      with torch.no_grad():
          mu, log_var = self.encoder(x)
          z = self.reparameterize(mu, log_var)
          reconstructed = self.decoder(z)
      return reconstructed