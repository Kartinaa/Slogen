from easydict import EasyDict
import numpy as np
import yaml
from utils.datasets.pl import PocketLigandPairDataset
import torch
from torch_geometric.data import DataLoader
from torch.utils.data import random_split
from utils.datasets import get_dataset  # adjust the import path as needed
import os
import shutil
import argparse
from tqdm.auto import tqdm
import torch
from torch.nn.utils import clip_grad_norm_
import torch.utils.tensorboard
# import torch_geometric
# assert not torch_geometric.__version__.startswith('2'), 'Please use torch_geometric lower than version 2.0.0'
from torch_geometric.loader import DataLoader
import torch
from torch.nn import Module, Sequential
from torch.nn import functional as F

from models.invariant import GVPerceptronVN, GVLinear

from models.embedding import AtomEmbedding
from models.common import embed_compose
from utils.datasets import *
from utils.transforms import *
from utils.misc import *
from utils.train import *

from utils.protein_ligand import PDBProtein, parse_sdf_file
from utils.data import ProteinLigandData, torchify_dict
from models.encoders.cftfm import CFTransformerEncoderVN
from models.GnnPredictor import GNNPredictor
###################################################################################################################

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/train.yml')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--logdir', type=str, default='./logs')
    args = parser.parse_args()

    # Load config
    # config_path = './configs/train.yml'
    config = load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(config.train.seed)
    
    # Logging
    ### Set up the log directory and logger
    log_dir = get_new_log_dir(args.logdir, prefix=config_name)
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
    shutil.copytree('./models', os.path.join(log_dir, 'models'))

    # Transfroms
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

    # Datasets and loaders
    logger.info('Loading dataset...')
    dataset, subsets = get_dataset(
        config.dataset,
        transform=transform,
    )
    train_dataset, val_dataset = subsets['train'], subsets['test']
        
    # train_size = int(0.8 * len(dataset))
    # val_size = len(dataset) - train_size
    # train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    logger.info(f"Train size: {len(train_dataset)}")
    logger.info(f"Val size: {len(val_dataset)}")
    follow_batch = []
    
    collate_exclude_keys = ['ligand_nbh_list']
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.train.batch_size, 
        shuffle=True,
        num_workers=config.train.num_workers,
        pin_memory=config.train.pin_memory,
        follow_batch=follow_batch,
        exclude_keys=collate_exclude_keys,
    )
    train_iterator = inf_iterator(train_loader)
    
    val_loader = DataLoader(val_dataset, config.train.batch_size, shuffle=False, follow_batch=follow_batch, exclude_keys = collate_exclude_keys,)

    # Model
    model = GNNPredictor(config.model, 
                        protein_atom_feature_dim = protein_featurizer.feature_dim, 
                        ligand_atom_feature_dim = ligand_featurizer.feature_dim,
                        ).to(args.device)
    logger.info(f'Num of parameters is: {np.sum([p.numel() for p in model.parameters()])}')
    print('Num of parameters is', np.sum([p.numel() for p in model.parameters()]))

    # Optimizer and scheduler
    optimizer = get_optimizer(config.train.optimizer, model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)
    
    # Training
    def train(it):
        optimizer.zero_grad()
        batch = next(train_iterator)
        embedding, fp = batch
        embedding = embedding.to(args.device)
        fp = fp.to(args.device)
        loss = model.get_loss(
            compose_feature = embedding.compose_feature.float(), 
            compose_pos = embedding.compose_pos,
            idx_ligand = embedding.idx_ligand_ctx_in_compose,
            idx_protein = embedding.idx_protein_in_compose,
            idx_dummy_atom = embedding.idx_dummy_in_compose,
            real_fp = fp,
            compose_knn_edge_index = embedding.compose_knn_edge_index,
            compose_knn_edge_feature = embedding.compose_knn_edge_feature,
            )
        
        loss.backward()
        optimizer.step()
        
        logger.info('[Train] Iter %d | Loss %.6f ' % (
            it, loss.item()
        ))
        writer.add_scalar('train/loss', loss, it)
        writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
        writer.flush()
    
    def validate(it):
        sum_loss, sum_n = np.zeros(1), 0   # num of loss
        with torch.no_grad():
            model.eval()
            for batch in tqdm(val_loader, desc='Validate'):
                embedding, fp = batch
                embedding = embedding.to(args.device)
                fp = fp.to(args.device)
                loss = model.get_loss(
                    compose_feature = embedding.compose_feature.float(), 
                    compose_pos = embedding.compose_pos,
                    idx_ligand = embedding.idx_ligand_ctx_in_compose,
                    idx_protein = embedding.idx_protein_in_compose,
                    idx_dummy_atom = embedding.idx_dummy_in_compose,
                    real_fp = fp,
                    compose_knn_edge_index = embedding.compose_knn_edge_index,
                    compose_knn_edge_feature = embedding.compose_knn_edge_feature,
                    )
                sum_loss = sum_loss + loss.cpu().numpy()
                sum_n += 1
        avg_loss = (sum_loss / sum_n).item()

        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        elif config.train.scheduler.type == 'warmup_plateau':
            scheduler.step_ReduceLROnPlateau(avg_loss)
        else:
            scheduler.step()
            
        logger.info('[Validate]  Iter %d | Loss %.6f ' % (
            it, avg_loss,
        ))
        writer.add_scalar('val/loss', avg_loss, it)
        writer.flush()
        return avg_loss
        
    try:
        model.train()
        for it in range(1, config.train.max_iters+1):
            try:
                train(it)
            except RuntimeError as e:
                logger.error('Runtime Error ' + str(e))
            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                validate(it)
                ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                torch.save({
                    'config': config,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'iteration': it,
                }, ckpt_path)
                model.train()
    except KeyboardInterrupt:
        logger.info('Terminating...')

