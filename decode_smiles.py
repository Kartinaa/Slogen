import os
import argparse
import numpy as np
from rdkit import Chem

from models.smiles_decoder import SMILESDecoder


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Decode latent vectors to SMILES using TransformerVAE')

    # Model configuration arguments
    parser.add_argument('--weight_dir', type=str, default='TransformerVAE/data/250000',
                        help='Directory containing model weights')
    parser.add_argument('--config_dir', type=str, default='TransformerVAE/decoding',
                        help='Directory containing configuration files')
    parser.add_argument('--default_configs', nargs='+', default=['decode_config'],
                        help='List of default config names')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to run the model on (cuda/cpu). If None, auto-detect')

    # Input data arguments
    parser.add_argument('--latent_mu', type=str, required=True,
                        help='Path to the mean latent vector (.npy file)')
    parser.add_argument('--latent_var', type=str, default=None,
                        help='Path to the variance latent vector (.npy file). Optional.')

    # Generation parameters
    parser.add_argument('--num_smiles', type=int, default=100,
                        help='Number of unique SMILES to generate')
    parser.add_argument('--max_attempts', type=int, default=1000,
                        help='Maximum number of generation attempts')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature for sampling. Higher values increase randomness')

    # Output arguments
    parser.add_argument('--output_folder', type=str, default='decode_latent_outputs',
                        help='Output file path for generated SMILES. If None, auto-generate based on num_smiles')

    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize decoder
    decoder = SMILESDecoder(
        weight_dir=args.weight_dir,
        config_dir=args.config_dir,
        default_configs=args.default_configs,
        device=args.device
    )

    # Load latent vectors
    latent_mu = np.load(args.latent_mu)
    latent_var = np.load(args.latent_var) if args.latent_var else None

    unique_smiles = set()

    # Generate mean SMILES (temperature=0 for deterministic output)
    mu_smi = decoder.decode_latent(latent_mu, latent_var, temperature=0)
    print(f"Mean SMILES: {mu_smi}")
    unique_smiles.add(mu_smi)

    print(f"Generating {args.num_smiles} unique SMILES...")
    for _ in range(args.max_attempts):
        smiles = decoder.decode_latent(latent_mu, latent_var, temperature=args.temperature)
        if Chem.MolFromSmiles(smiles) is not None:
            unique_smiles.add(smiles)
        if len(unique_smiles) >= args.num_smiles:
            break

    print(f"Generated {len(unique_smiles)} unique SMILES.")

    # Determine output file path
    if args.output_folder is None:
        output_path = os.path.join(decoder.result_dir, f"generated_{args.num_smiles}_unique.smi")
    else:
        os.makedirs(args.output_folder, exist_ok=True)
        output_path = os.path.join(args.output_folder, f"generated_{args.num_smiles}_unique.smi")

    # Save to .smi file
    with open(output_path, 'w') as f:
        for smi in sorted(unique_smiles):
            f.write(smi + '\n')

    print(f"Saved to {output_path}")


if __name__ == '__main__':
    main()
