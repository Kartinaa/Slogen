import sys, os
import yaml
import torch
import numpy as np
from addict import Dict

from TransformerVAE.src.utils.path import make_result_dir
from TransformerVAE.src.utils.logger import default_logger
from TransformerVAE.src.utils.args import load_config
from TransformerVAE.src.models import Model
from TransformerVAE.src.process import get_process
from TransformerVAE.src.dataset import get_dataloader

class SMILESEncoder:
    def __init__(self, weight_dir="TransformerVAE/data/250000", config_dir="TransformerVAE/featurization", default_configs=['encode_config'], device=None):
        """Initialize the SMILES encoder with model and configuration.
        
        Args:
            weight_dir (str): Directory containing model weights (each module saved separately)
            config_dir (str): Directory containing configuration files
            default_configs (list): List of default config names
            device (str): Device to run the model on ('cuda' or 'cpu')
        """
        # Set up sys.argv for load_config - using weight_dir as weight_path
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
        # Load weights from directory
        self.model.load(path=weight_dir, strict=False)
        self.model.to(self.device)
        self.model.eval()
        
        # Get processes
        self.processes = [get_process(**p) for p in self.config.processes]

    def encode_smiles(self, tokens):
        """Encode a single tokenized SMILES sequence.
        
        Args:
            tokens (list): List of integers representing tokenized SMILES
            
        Returns:
            tuple: (mu, sigma) where each is a numpy array
        """
        # Convert to tensor and add batch dimension
        tokens_tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(self.device)
        
        # Create a batch dictionary similar to what the dataloader would provide
        batch = {'input': tokens_tensor}
        
        # Process through model
        with torch.no_grad():
            self.model(batch, processes=self.processes)
            mu = batch['mu'].cpu().numpy()[0]  # Return numpy array directly
            var = batch['var'].cpu().numpy()[0]  # Return numpy array directly
            
        return mu, var

    def encode_smiles_batch(self, tokens_list):
        """Encode a batch of tokenized SMILES sequences.
        
        Args:
            tokens_list (list): List of lists, where each inner list contains integers representing tokenized SMILES
            
        Returns:
            tuple: (mu_list, sigma_list) where each is a numpy array
        """
        # Pad sequences to same length
        max_len = max(len(tokens) for tokens in tokens_list)
        padded_tokens = [tokens + [0] * (max_len - len(tokens)) for tokens in tokens_list]
        
        # Convert to tensor
        tokens_tensor = torch.tensor(padded_tokens, dtype=torch.long).to(self.device)
        
        # Create batch dictionary
        batch = {'input': tokens_tensor}
        
        # Process through model
        with torch.no_grad():
            self.model(batch, processes=self.processes)
            mu_list = batch['mu'].cpu().numpy()  # Return numpy array directly
            var_list = batch['var'].cpu().numpy()  # Return numpy array directly
            
        return mu_list, var_list

def main():
    # Example usage with default weight directory
    encoder = SMILESEncoder()
    
    # Example single SMILES encoding
    tokens = [1, 45, 38, 2]  # Example tokenized SMILES
    mu, var = encoder.encode_smiles(tokens)
    print("Single SMILES encoding:")
    print("mu:", mu)
    print("var:", var)
    
    # Example batch encoding
    tokens_batch = [
        [1, 45, 38, 2],
        [1, 30, 25, 40, 2]
    ]
    mu_batch, var_batch = encoder.encode_smiles_batch(tokens_batch)
    print("\nBatch SMILES encoding:")
    print("mu_batch:", mu_batch)
    print("var_batch:", var_batch)

if __name__ == '__main__':
    main() 