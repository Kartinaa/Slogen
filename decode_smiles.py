import sys, os
import yaml
import torch
import numpy as np
import argparse
from addict import Dict
import rdkit
from rdkit import Chem

from TransformerVAE.src.utils.path import make_result_dir
from TransformerVAE.src.utils.logger import default_logger
from TransformerVAE.src.utils.args import load_config
from TransformerVAE.src.models import Model
from TransformerVAE.src.process import get_process
from TransformerVAE.src.datasets.tokenizer import VocabularyTokenizer

class SMILESDecoder:
    def __init__(self, weight_dir="TransformerVAE/data/250000", config_dir="TransformerVAE/decoding", default_configs=['decode_config'], device=None):
        """Initialize the SMILES decoder with model and configuration.
        
        Args:
            weight_dir (str): Directory containing model weights
            config_dir (str): Directory containing configuration files
            default_configs (list): List of default config names
            device (str): Device to run the model on ('cuda' or 'cpu')
        """
        # Set up sys.argv for load_config
        sys.argv = [sys.argv[0], f'--weight={weight_dir}']
        
        self.config = load_config(config_dir=config_dir, default_configs=default_configs)
        
        # Set up result directory and logger
        self.result_dir = make_result_dir(**self.config.result_dir)
        self.logger = default_logger(self.result_dir+"/log.txt", **self.config.logger)
        
        # Save config
        with open(os.path.join(self.result_dir, "config.yaml"), 'w') as f:
            yaml.dump(self.config.to_dict(), f, sort_keys=False)

        # Set device
        if device is None:
            self.device = torch.device('cuda', index=self.config.gpuid or 0) \
                if torch.cuda.is_available() else torch.device('cpu')
        else:
            self.device = torch.device(device)
        self.logger.warning(f"DEVICE: {self.device}")
        
        # Initialize model
        self.logger.info("Preparing model...")
        self.model = Model(self.logger, **self.config.model)
        self.model.load(path=weight_dir, strict=False)
        self.model.to(self.device)
        self.model.eval()
        
        # Get processes
        self.processes = [get_process(**p) for p in self.config.processes]
        
        # Initialize tokenizer
        with open(self.config.voc_file) as f:
            self.tokenizer = VocabularyTokenizer(f.read().splitlines())

    def decode_latent(self, latent_vector, latent_var=None, temperature=1.0):
        """
        Decode a single latent vector to SMILES.
        Args:
            latent_vector (numpy.ndarray): Mean vector of the latent space
            latent_var (numpy.ndarray, optional): Variance vector of the latent space. If provided, 
                                                reparameterization will be performed.
            temperature (float, optional): Temperature for sampling. Higher values increase randomness.
                                         Default is 1.0.
            
        Returns:
            str: Decoded SMILES string
        """
        # Convert to tensor and add batch dimension
        if latent_var is not None:
            # Perform reparameterization: z = μ + σ * ε, where ε ~ N(0, I)
            epsilon = np.random.randn(*latent_vector.shape)
            latent_vector = latent_vector + np.sqrt(latent_var) * epsilon * temperature
            
        latent_tensor = torch.tensor(latent_vector, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Create a batch dictionary
        batch = {
            'latent': latent_tensor,
            'batch_size': 1  # Add batch_size for single sample
        }
        
        # Process through model
        with torch.no_grad():
            self.model(batch, processes=self.processes)
            tokens = batch['greedy'].cpu().numpy()[0]  # Get the output tokens from 'greedy' key
            
        # Convert tokens to SMILES
        smiles = self.tokenizer.detokenize(tokens)
        return smiles

    def decode_latent_batch(self, latent_vectors, latent_vars=None, temperature=1.0):
        """
        Decode a batch of latent vectors to SMILES.
        Args:
            latent_vectors (numpy.ndarray): Array of mean vectors of the latent space
            latent_vars (numpy.ndarray, optional): Array of variance vectors of the latent space. 
                                                 If provided, reparameterization will be performed.
            temperature (float, optional): Temperature for sampling. Higher values increase randomness.
                                         Default is 1.0.
            
        Returns:
            list: List of decoded SMILES strings
        """
        # Convert to tensor
        if latent_vars is not None:
            # Perform reparameterization: z = μ + σ * ε, where ε ~ N(0, I)
            epsilon = np.random.randn(*latent_vectors.shape)
            latent_vectors = latent_vectors + np.sqrt(latent_vars) * epsilon * temperature
            
        latent_tensor = torch.tensor(latent_vectors, dtype=torch.float32).to(self.device)
        
        # Create batch dictionary
        batch = {
            'latent': latent_tensor,
            'batch_size': len(latent_vectors)  # Add batch_size for multiple samples
        }
        
        # Process through model
        with torch.no_grad():
            self.model(batch, processes=self.processes)
            tokens_list = batch['greedy'].cpu().numpy()  # Get the output tokens from 'greedy' key
            
        # Convert tokens to SMILES
        smiles_list = [self.tokenizer.detokenize(tokens) for tokens in tokens_list]
        return smiles_list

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
        output_path = os.path.join(args.output_folder, f"generated_{args.num_smiles}_unique.smi")
    
    # Save to .smi file
    with open(output_path, 'w') as f:
        for smi in sorted(unique_smiles):
            f.write(smi + '\n')

    print(f"Saved to {output_path}")

if __name__ == '__main__':
    main() 