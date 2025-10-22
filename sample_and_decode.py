import os
import argparse
import torch
import numpy as np
from tqdm.auto import tqdm
import shutil
import logging
import sys
import yaml
from addict import Dict
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from datetime import datetime

# Import from sample_letent.py
from utils.datasets import get_dataset
from models.sample import *
from utils.transforms import *
from utils.misc import *
from models.GnnPredictor import GNNPredictor
from utils.protein_ligand import PDBProtein, parse_sdf_file
from utils.data import ProteinLigandData, torchify_dict

# Import from decode_smiles.py
from TransformerVAE.src.utils.path import make_result_dir
from TransformerVAE.src.utils.logger import default_logger
from TransformerVAE.src.utils.args import load_config as load_transformer_config
from TransformerVAE.src.models import Model
from TransformerVAE.src.process import get_process
from TransformerVAE.src.datasets.tokenizer import VocabularyTokenizer


def load_data(pocket_path: str, ligand_path: str) -> ProteinLigandData:
    '''
    Loads the protein and ligand data (parent fragment) from the given paths and returns a ProteinLigandData object.
    '''
    logger = logging.getLogger('sample')
    logger.info(f'Loading protein from: {pocket_path}')
    pocket_dict = PDBProtein(pocket_path).to_dict_atom()
    logger.info(f'Loading ligand from: {ligand_path}')
    ligand_dict = parse_sdf_file(ligand_path)
    logger.info(f'Creating ProteinLigandData object...')
    data = ProteinLigandData.from_protein_ligand_dicts(
        protein_dict=torchify_dict(pocket_dict),
        ligand_dict=torchify_dict(ligand_dict),
    )
    logger.info(f'Data loaded successfully. Protein atoms: {len(pocket_dict["element"])}, Ligand atoms: {len(ligand_dict["element"])}')
    return data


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
        original_argv = sys.argv.copy()
        sys.argv = [sys.argv[0], f'--weight={weight_dir}']
        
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
        
        # Restore original argv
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


def sample_latent(args, logger):
    """Run the latent sampling process from sample_letent.py"""
    # Load config
    logger.info(f'Loading config from: {args.config}')
    config = load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(config.sample.seed)
    logger.info(f'Random seed set to: {config.sample.seed}')
    
    # Copy input files to log directory
    logger.info('Copying input files to log directory...')
    shutil.copyfile(args.config, os.path.join(args.outdir, os.path.basename(args.config)))    
    shutil.copyfile(args.pocket_path, os.path.join(args.outdir, os.path.basename(args.pocket_path)))  
    shutil.copyfile(args.ligand_path, os.path.join(args.outdir, os.path.basename(args.ligand_path)))
    shutil.copyfile(args.checkpoint, os.path.join(args.outdir, os.path.basename(args.checkpoint)))
    gt_file_name = args.ligand_path.replace("with_dummy.sdf", "gt.sdf")
    if os.path.exists(gt_file_name):
        shutil.copyfile(gt_file_name, os.path.join(args.outdir, os.path.basename(gt_file_name)))
    
    # Prepare transforms
    logger.info('Initializing transforms...')
    protein_featurizer = FeaturizeProteinAtom()
    ligand_featurizer = FeaturizeLigandAtom()
    composer = AtomComposer_no_mask(protein_featurizer.feature_dim, ligand_featurizer.feature_dim, 32)
    transform = Compose([
        RefineData(),
        LigandCountNeighbors(),
        protein_featurizer,
        ligand_featurizer,
        composer
    ])
    logger.info(f'Transform pipeline initialized with feature dimensions - Protein: {protein_featurizer.feature_dim}, Ligand: {ligand_featurizer.feature_dim}')

    # Load and transform data
    logger.info('Loading and transforming structural data...')
    try:
        data = load_data(args.pocket_path, args.ligand_path)
        logger.info('Applying transforms to data...')
        data = transform(data)
        ### Create a index indicating the dummy atom index in combined graph.
        dummy_idx = torch.nonzero(data.ligand_dummy_label).view(-1)[0].item()
        data.idx_dummy_in_compose = torch.tensor(dummy_idx, dtype=torch.long)
        data = data.to(args.device)
        logger.info(f'Data successfully transformed and moved to device: {args.device}')
    except Exception as e:
        logger.error(f'Error during data loading/transformation: {str(e)}')
        raise

    # Load model
    logger.info(f'Loading model from checkpoint: {args.checkpoint}')
    try:
        ckpt = torch.load(args.checkpoint, map_location=args.device)
        model = GNNPredictor(
            ckpt['config'].model,
            protein_atom_feature_dim=protein_featurizer.feature_dim,
            ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ).to(args.device)
        model.load_state_dict(ckpt['model'])
        model.eval()
        logger.info('Model loaded successfully')
    except Exception as e:
        logger.error(f'Error loading model: {str(e)}')
        raise

    # Inference
    logger.info('Starting inference...')
    try:
        with torch.no_grad():
            logger.info('Preparing input tensors...')
            predicted_mu, predicted_var = model.sample_latent(
                compose_feature=data.compose_feature.float(),
                compose_pos=data.compose_pos.float(),
                idx_ligand=data.idx_ligand_ctx_in_compose,
                idx_protein=data.idx_protein_in_compose,
                idx_dummy_atom=data.idx_dummy_in_compose,
                compose_knn_edge_index=data.compose_knn_edge_index,
                compose_knn_edge_feature=data.compose_knn_edge_feature,
            )
            logger.info(f'Inference completed. Output shape: {predicted_mu.shape}')
            
            # Save output
            mu_path = os.path.join(args.outdir, f'sampled_latent_mu.npy')
            logger.info(f'Saving mu output to: {mu_path}')
            np.save(mu_path, predicted_mu.cpu().numpy())
            var_path = os.path.join(args.outdir, f'sampled_latent_var.npy')
            logger.info(f'Saving var output to: {var_path}')
            np.save(var_path, predicted_var.cpu().numpy())
            logger.info(f'Output saved successfully')
            
            return mu_path, var_path
    except Exception as e:
        logger.error(f'Error during inference: {str(e)}')
        raise


def neutralize_smiles(smiles: str, logger=None) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        if logger: logger.warning(f"Invalid SMILES: {smiles}")
        return smiles
    try:
        uncharger = rdMolStandardize.Uncharger()   # handles most real-world cases
        mol = uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception as e:
        if logger: logger.warning(f"Neutralization failed for {smiles}: {e}")
        return smiles

def fix_radicals(smiles: str, logger=None) -> str:
    """
    Attempt to fix free radicals by adding hydrogens and adjusting charges.
    Only handles simple cases (e.g. N, O, C with one radical electron).
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            if logger: logger.warning(f"Invalid SMILES: {smiles}")
            return smiles
        mol = Chem.RWMol(mol)
        changed = False
        for atom in mol.GetAtoms():
            n_rad = atom.GetNumRadicalElectrons()
            if n_rad > 0:
                # Try to add hydrogens to quench the radical
                atom.SetNumRadicalElectrons(0)
                atom.SetNumExplicitHs(atom.GetNumExplicitHs() + n_rad)
                changed = True
        if changed:
            mol = mol.GetMol()
            Chem.SanitizeMol(mol)
        else:
            mol = mol.GetMol()
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception as e:
        if logger: logger.warning(f"Error fixing radicals: {e}")
        return smiles


def decode_smiles_from_latent(mu_path, var_path, args, logger):
    """Decode SMILES from the sampled latent vectors"""
    logger.info('Starting SMILES decoding process...')
    
    # Initialize SMILES decoder
    logger.info('Initializing SMILES decoder...')
    decoder = SMILESDecoder(
        weight_dir=args.transformer_weight_dir,
        config_dir=args.transformer_config_dir,
        default_configs=args.transformer_default_configs,
        device=args.device
    )
    
    # Load latent vectors
    logger.info(f'Loading latent vectors from: {mu_path} and {var_path}')
    latent_mu = np.load(mu_path)
    latent_var = np.load(var_path)
    
    # Generate SMILES
    unique_smiles = set()
    max_attempts = args.max_attempts
    temperature = args.temperature
    
    logger.info(f'Generating {args.num_smiles} unique SMILES with temperature {temperature}...')
    
    # First, get the mean prediction (temperature=0) and neutralize it
    mu_smi = decoder.decode_latent(latent_mu, latent_var, temperature=0)
    logger.info(f'Original mean prediction SMILES: {mu_smi}')
    
    # Neutralize the mean prediction
    mu_smi_neutralized = neutralize_smiles(mu_smi, logger)
    mu_smi_radical_fixed = fix_radicals(mu_smi_neutralized, logger)
    logger.info(f'Neutralized mean prediction SMILES: {mu_smi_neutralized}')
    logger.info(f'Radical-fixed mean prediction SMILES: {mu_smi_radical_fixed}')
    if Chem.MolFromSmiles(mu_smi_radical_fixed) is not None:
        unique_smiles.add(mu_smi_radical_fixed)
    
    # Create progress bar that tracks unique_smiles length
    pbar = tqdm(total=args.num_smiles, desc="Generating unique SMILES", 
                initial=len(unique_smiles), unit="SMILES")
    
    # Generate additional SMILES with specified temperature
    for attempt in range(max_attempts):
        smiles = decoder.decode_latent(latent_mu, latent_var, temperature=temperature)
        # Neutralize each generated SMILES
        smiles_neutralized = neutralize_smiles(smiles, logger)
        smiles_radical_fixed = fix_radicals(smiles_neutralized, logger)
        
        if Chem.MolFromSmiles(smiles_neutralized) is not None:
            initial_len = len(unique_smiles)
            unique_smiles.add(smiles_radical_fixed)
            # Update progress bar only if we added a new unique SMILES
            if len(unique_smiles) > initial_len:
                pbar.update(1)
        
        if len(unique_smiles) >= args.num_smiles:
            break
    
    pbar.close()
    logger.info(f'Generated {len(unique_smiles)} unique neutralized SMILES from {attempt + 1} attempts.')
    
    # Create output filename with checkpoint information
    checkpoint_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    output_filename = f"generated_{len(unique_smiles)}_unique_neutralized_{checkpoint_name}.smi"
    output_path = os.path.join(args.outdir, output_filename)
    
    # Save to .smi file
    logger.info(f'Saving neutralized SMILES to: {output_path}')
    with open(output_path, 'w') as f:
        for smi in sorted(unique_smiles):
            f.write(smi + '\n')
    
    logger.info(f'Neutralized SMILES saved successfully to: {output_path}')
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Sample latent vectors and decode to SMILES')
    
    # Arguments from sample_letent.py
    parser.add_argument('--pocket_path', type=str, required=True, 
                        help='Path to protein file, residues within 6A of ligand')
    parser.add_argument('--ligand_path', type=str, required=True, 
                        help='Path to parent fragment file')
    parser.add_argument('--config', type=str, default='./configs/sample_latent.yml',
                        help='Path to sampling configuration file')
    parser.add_argument('--checkpoint', type=str, required=True, 
                        help='Path to trained model checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run on (cuda/cpu)')
    parser.add_argument('--outdir', type=str, default='./sample_and_decode_outputs',
                        help='Output directory for results')
    
    # Arguments for SMILES decoding
    parser.add_argument('--transformer_weight_dir', type=str, default='TransformerVAE/data/250000',
                        help='Directory containing TransformerVAE model weights')
    parser.add_argument('--transformer_config_dir', type=str, default='TransformerVAE/decoding',
                        help='Directory containing TransformerVAE configuration files')
    parser.add_argument('--transformer_default_configs', nargs='+', default=['decode_config'],
                        help='List of default config names for TransformerVAE')
    parser.add_argument('--num_smiles', type=int, default=50,
                        help='Number of unique SMILES to generate')
    parser.add_argument('--max_attempts', type=int, default=1000,
                        help='Maximum attempts to generate unique SMILES')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature for SMILES generation (higher = more random)')
    
    args = parser.parse_args()

    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    args.outdir = os.path.join(args.outdir, timestamp)
    
    # Create output directory
    logger = logging.getLogger('sample_and_decode')
    logger.info(f'Creating timestamped output directory: {args.outdir}')
    os.makedirs(args.outdir, exist_ok=True)
    
    # Set up logging
    log_file = os.path.join(args.outdir, 'sample_and_decode.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger('sample_and_decode')
    
    logger.info('Starting combined sampling and decoding process...')
    logger.info(f'Arguments: {args}')
    
    try:
        # Step 1: Sample latent vectors
        logger.info('=' * 50)
        logger.info('STEP 1: SAMPLING LATENT VECTORS')
        logger.info('=' * 50)
        mu_path, var_path = sample_latent(args, logger)
        
        # Step 2: Decode SMILES from latent vectors
        logger.info('=' * 50)
        logger.info('STEP 2: DECODING SMILES FROM LATENT VECTORS')
        logger.info('=' * 50)
        smiles_output_path = decode_smiles_from_latent(mu_path, var_path, args, logger)
        
        logger.info('=' * 50)
        logger.info('PROCESS COMPLETED SUCCESSFULLY')
        logger.info('=' * 50)
        logger.info(f'Final output files:')
        logger.info(f'  - Latent mu: {mu_path}')
        logger.info(f'  - Latent var: {var_path}')
        logger.info(f'  - SMILES: {smiles_output_path}')
        logger.info(f'  - Log: {log_file}')
        
    except Exception as e:
        logger.error(f'Error during processing: {str(e)}')
        raise


if __name__ == '__main__':
    main() 