import os
import argparse
import torch
import numpy as np
from tqdm.auto import tqdm
import shutil
import logging

from utils.datasets import get_dataset
from models.sample import *
from utils.transforms import *
from utils.misc import *
from models.GnnPredictor import GNNPredictor
from utils.protein_ligand import PDBProtein, parse_sdf_file
from utils.data import ProteinLigandData, torchify_dict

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pocket_path', type=str, required=True, 
                        help='Path to protein file, residues within 6A of ligand')
    parser.add_argument('--ligand_path', type=str, required=True, 
                        help='Path to parent fragment file')
    parser.add_argument('--config', type=str, default='./configs/sample_latent.yml')
    parser.add_argument('--checkpoint', type=str, required=True, 
                        help='Path to trained model checkpoint')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--outdir', type=str, default='./sample_latent_outputs')
    args = parser.parse_args()

    # Create output directory
    logger = logging.getLogger('sample')
    logger.info(f'Creating output directory: {args.outdir}')
    os.makedirs(args.outdir, exist_ok=True)

    # Load config
    logger.info(f'Loading config from: {args.config}')
    config = load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(config.sample.seed)
    logger.info(f'Random seed set to: {config.sample.seed}')
    
    # Logging setup
    log_dir = get_new_log_dir(args.outdir, prefix='%s_%s' % (
        config_name, 
        os.path.basename(args.pocket_path) + '_' + os.path.basename(args.ligand_path),
    ))
    logger = get_logger('sample', log_dir)
    logger.info('Starting sampling process...')
    logger.info(f'Arguments: {args}')
    logger.info(f'Configuration: {config}')
    
    # Copy input files to log directory
    logger.info('Copying input files to log directory...')
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))    
    shutil.copyfile(args.pocket_path, os.path.join(log_dir, os.path.basename(args.pocket_path)))  
    shutil.copyfile(args.ligand_path, os.path.join(log_dir, os.path.basename(args.ligand_path)))
    shutil.copyfile(args.checkpoint, os.path.join(log_dir, os.path.basename(args.checkpoint)))
    gt_file_name = args.ligand_path.replace("with_dummy.sdf", "gt.sdf")
    shutil.copyfile(gt_file_name, os.path.join(log_dir, os.path.basename(gt_file_name)))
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
            output_path = os.path.join(log_dir, f'sampled_latent_mu.npy')
            logger.info(f'Saving output to: {output_path}')
            np.save(output_path, predicted_mu.cpu().numpy())
            output_path = os.path.join(log_dir, f'sampled_latent_var.npy')
            logger.info(f'Saving output to: {output_path}')
            np.save(output_path, predicted_var.cpu().numpy())
            logger.info(f'Output saved successfully')
    except Exception as e:
        logger.error(f'Error during inference: {str(e)}')
        raise

    logger.info('Sampling process completed successfully')

if __name__ == '__main__':
    main()
