import argparse
import torch
from plot import save_grid
from model import VAE, Encoder, Decoder, ModernEncoder, ModernDecoder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights_path', type=str, default='pretrained/mnist10_d20_legacy_anneal.pth')
    ap.add_argument('--latent_dim', type=int, default=20)
    ap.add_argument('--num_of_samples', type=int, default=5, help='Number of samples to generate')
    ap.add_argument('--modern', action='store_true', help='Use ModernEncoder/Decoder architecture')
    ap.add_argument('--output', type=str, default='generated.png', help='Output path for the image grid')

    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    encoder = ModernEncoder if args.modern else Encoder
    decoder = ModernDecoder if args.modern else Decoder

    model = VAE(latent_dim=args.latent_dim, encoder=encoder, decoder=decoder, num_samples=1)

    try:
        model.load_state_dict(torch.load(args.weights_path, map_location=device))
    except RuntimeError as e:
        print(f"Failed to load weights: {e}")
        print("Hint: make sure --latent_dim and --modern match the model that was trained.")
        exit(1)

    model.to(device)
    model.eval()

    with torch.inference_mode():
        samples = model.generate(args.num_of_samples, device)
        samples = samples.view(args.num_of_samples, 28, 28).cpu()

    save_grid(samples, args.output)


if __name__ == '__main__':
    main()







