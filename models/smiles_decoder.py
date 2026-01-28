"""
Shared SMILES decoder module for decoding latent vectors to SMILES strings.
Uses TransformerVAE for the actual decoding.
"""
import sys
import os
import yaml
import torch
import numpy as np

from TransformerVAE.src.utils.path import make_result_dir
from TransformerVAE.src.utils.logger import default_logger
from TransformerVAE.src.utils.args import load_config as load_transformer_config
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
        # Save and restore sys.argv to avoid side effects
        original_argv = sys.argv.copy()
        sys.argv = [sys.argv[0], f'--weight={weight_dir}']

        try:
            self.config = load_transformer_config(config_dir=config_dir, default_configs=default_configs)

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
        finally:
            # Always restore original argv
            sys.argv = original_argv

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
            # Perform reparameterization: z = mu + sigma * epsilon, where epsilon ~ N(0, I)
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
            # Perform reparameterization: z = mu + sigma * epsilon, where epsilon ~ N(0, I)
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
