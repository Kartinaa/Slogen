import os
import gc
import argparse
import shutil

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

from utils.datasets import get_dataset
from utils.transforms import create_transform_pipeline
from utils.misc import load_config, seed_all, get_new_log_dir, get_logger
from utils.train import inf_iterator, get_optimizer, get_scheduler
from models.GnnPredictor import GNNPredictor
###################################################################################################################

def cleanup_memory():
    """Helper function to clean up GPU memory"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/train.yml')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--logdir', type=str, default='./logs')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    args = parser.parse_args()

    # Load config
    # config_path = './configs/train.yml'
    config = load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(config.train.seed)
    
    # Logging
    ### Set up the log directory and logger
    log_dir = get_new_log_dir(args.logdir, prefix=config_name) if args.resume is None else args.logdir
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    if args.resume is None:
        shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
        shutil.copytree('./models', os.path.join(log_dir, 'models'))

    # Transforms
    transform, protein_featurizer, ligand_featurizer = create_transform_pipeline(knn=32, use_mask=False)

    # Datasets and loaders
    logger.info('Loading dataset...')
    dataset, subsets = get_dataset(
        config = config.dataset,
        transform = transform,
    )
    train_dataset, val_dataset = subsets['train'], subsets['test']
    
    # logger.info('Loading dataset...')
    # dataset = get_dataset(
    #     config.dataset,
    #     transform=transform,
    # )
    # train_size = int(0.8 * len(dataset))
    # val_size = len(dataset) - train_size
    # train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    logger.info(f"Train size: {len(train_dataset)}")
    logger.info(f"Val size: {len(val_dataset)}")
    
    follow_batch = []
    collate_exclude_keys = ['ligand_nbh_list']
    
    # Use a single worker if CUDA is enabled to avoid multiprocessing issues
    num_workers = 0 if torch.cuda.is_available() else config.train.num_workers
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.train.batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config.train.pin_memory,
        follow_batch=follow_batch,
        exclude_keys=collate_exclude_keys,
    )
    train_iterator = inf_iterator(train_loader)
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.train.pin_memory,
        follow_batch=follow_batch,
        exclude_keys=collate_exclude_keys,
    )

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

    # Resume from checkpoint if specified
    start_iter = 1
    best_val_loss = float('inf')
    if args.resume is not None and os.path.isfile(args.resume):
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_iter = checkpoint.get('iteration', 1)
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        logger.info(f"Resumed from checkpoint {args.resume} at iteration {start_iter} with val_loss {best_val_loss}")
        print(f"Resumed from checkpoint {args.resume} at iteration {start_iter} with val_loss {best_val_loss}")
    
    # Training
    def train(it):
        model.train()
        optimizer.zero_grad()
        try:
            batch = next(train_iterator)
            embedding, mu, var = batch
            embedding = embedding.to(args.device)
            mu = mu.to(args.device)
            var = var.to(args.device) + 1e-8  # This ensures variance is always positive
            
            loss = model.get_loss(
                compose_feature=embedding.compose_feature.float(),
                compose_pos=embedding.compose_pos.float(),  # Ensure float type
                idx_ligand=embedding.idx_ligand_ctx_in_compose,
                idx_protein=embedding.idx_protein_in_compose,
                idx_dummy_atom=embedding.idx_dummy_in_compose,
                mu_true=mu,
                var_true=var,
                compose_knn_edge_index=embedding.compose_knn_edge_index,
                compose_knn_edge_feature=embedding.compose_knn_edge_feature.float(),  # Ensure float type
            )
            
            if not torch.isfinite(loss):
                logger.error(f'Loss is {loss}, skipping batch')
                return
            
            loss.backward()
            if config.train.get('clip_grad', None):
                clip_grad_norm_(model.parameters(), config.train.clip_grad)
            optimizer.step()
            
            logger.info('[Train] Iter %d | Loss %.6f ' % (it, loss.item()))
            writer.add_scalar('train/loss', loss, it)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
            writer.flush()
            
        except RuntimeError as e:
            logger.error('Runtime Error in training: ' + str(e))
            cleanup_memory()
            raise e
        
        except Exception as e:
            logger.error('Unexpected error in training: ' + str(e))
            cleanup_memory()
            raise e
            
    def validate(it):
        sum_loss, sum_n = np.zeros(1), 0
        best_val_loss = float('inf')
        with torch.no_grad():
            model.eval()
            for batch in tqdm(val_loader, desc='Validate'):
                try:
                    embedding, mu, var = batch
                    embedding = embedding.to(args.device)
                    mu = mu.to(args.device)
                    var = var.to(args.device) + 1e-8  # This ensures variance is always positive
                    
                    loss = model.get_loss(
                        compose_feature=embedding.compose_feature.float(),
                        compose_pos=embedding.compose_pos.float(),
                        idx_ligand=embedding.idx_ligand_ctx_in_compose,
                        idx_protein=embedding.idx_protein_in_compose,
                        idx_dummy_atom=embedding.idx_dummy_in_compose,
                        mu_true=mu, var_true=var,  # Fixed parameter names
                        compose_knn_edge_index=embedding.compose_knn_edge_index,
                        compose_knn_edge_feature=embedding.compose_knn_edge_feature.float(),
                    )
                    
                    if torch.isfinite(loss):
                        sum_loss = sum_loss + loss.cpu().numpy()
                        sum_n += 1
                    
                except Exception as e:
                    logger.error(f'Error in validation batch: {str(e)}')
                    continue
                
                finally:
                    # Move tensors to CPU to free up GPU memory
                    if torch.cuda.is_available():
                        del embedding, mu, var
                        torch.cuda.empty_cache()
                    
            
        avg_loss = (sum_loss / sum_n).item() if sum_n > 0 else float('inf')
        logger.info('[Validate]  Iter %d | Loss %.6f ' % (it, avg_loss))
        writer.add_scalar('val/loss', avg_loss, it)
        writer.flush()
        return avg_loss

    try:
        model.train()
        # best_val_loss is now set above
        for it in range(start_iter, config.train.max_iters+1):
            try:
                train(it)
                
                if it % config.train.val_freq == 0 or it == config.train.max_iters:
                    val_loss = validate(it)
                    
                    # Save regular checkpoint
                    ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                    torch.save({
                        'config': config,
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'iteration': it,
                        'val_loss': val_loss
                    }, ckpt_path)
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_path = os.path.join(ckpt_dir, 'best_model.pt')
                        torch.save({
                            'config': config,
                            'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(),
                            'iteration': it,
                            'best_val_loss': best_val_loss
                        }, best_path)
                        logger.info(f'Saved best model with loss: {best_val_loss:.6f}')

                    if config.train.scheduler.type == 'plateau':
                        scheduler.step(val_loss)
                    elif config.train.scheduler.type == 'warmup_plateau':
                        scheduler.step_ReduceLROnPlateau(val_loss)
                    else:
                        scheduler.step()
                    
            except RuntimeError as e:
                logger.error('Runtime Error in main loop: ' + str(e))
                cleanup_memory()
                continue
                
            except KeyboardInterrupt:
                logger.info('Training interrupted by user')
                cleanup_memory()
                break
                
            except Exception as e:
                logger.error('Unexpected error in main loop: ' + str(e))
                cleanup_memory()
                break
                
    finally:
        cleanup_memory()
        writer.close()
        logger.info('Training finished')

if __name__ == '__main__':
    # Set multiprocessing start method to 'spawn'
    if torch.cuda.is_available():
        # Set start method to 'spawn' for CUDA support
        try:
            mp.set_start_method('spawn')
        except RuntimeError:
            pass  # method already set
        
    main()

