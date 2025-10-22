"""
Molecular Properties Calculation Module

This module provides functions to calculate various molecular properties
for SMILES strings including QED, SA score, and other descriptors.
"""

import pandas as pd
import numpy as np
import itertools
from rdkit import Chem
from rdkit.Chem import QED, Descriptors, AllChem, DataStructs
from rdkit.Chem import rdMolDescriptors
import warnings
from utils.sascorer import calculateScore   
warnings.filterwarnings('ignore')
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os

def load_unique_smiles(smi_files):
    if isinstance(smi_files, str):
        smi_files = [smi_files]
    smiles_set = set()
    for smi_file in smi_files:
        if not os.path.isfile(smi_file):
            print(f"Warning: File {smi_file} not found.")
            continue
        with open(smi_file, 'r') as f:
            for line in f:
                tokens = line.strip().split()
                if tokens:
                    mol = Chem.MolFromSmiles(tokens[0])
                    if mol:
                        smiles_set.add(Chem.MolToSmiles(mol, canonical=True))
    return list(smiles_set)

def smiles_to_ecfp4(smiles_list, n_bits=2048):
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
            arr = np.zeros((n_bits,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, arr)
            fps.append(arr)
    return np.array(fps)

def draw_tsne_from_smi_groups(group1_files, group2_files, group3_files, labels=["Group 1", "Group 2", "Group 3"], title="t-SNE of Molecule Sets"):
    from rdkit import DataStructs

    # Load and deduplicate SMILES
    group1 = load_unique_smiles(group1_files)
    group2 = load_unique_smiles(group2_files)
    group3 = load_unique_smiles(group3_files)

    # Combine all
    all_smiles = group1 + group2 + group3
    all_labels = (
        [labels[0]] * len(group1)
        + [labels[1]] * len(group2)
        + [labels[2]] * len(group3)
    )

    # Fingerprint vectors
    fps = smiles_to_ecfp4(all_smiles)

    # PCA
    pca = PCA(n_components=50, random_state=42)
    coords = pca.fit_transform(fps)

    # t-SNE
    tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate='auto')
    coords = tsne.fit_transform(coords)

    # Plot
    plt.figure(figsize=(8, 6))
    colors = ["red", "green", "blue"]
    for i, label in enumerate(labels):
        idxs = [j for j, l in enumerate(all_labels) if l == label]
        plt.scatter(coords[idxs, 0], coords[idxs, 1], label=label, alpha=0.6, s=25, c=colors[i])

    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend()
    plt.tight_layout()
    plt.show()

def calculate_internal_diversity_from_files(smi_files):
    """Calculate Internal Diversity from one or multiple .smi files in a list format."""
    if isinstance(smi_files, str):
        smi_files = [smi_files]  # convert to list if single file

    smiles_set = set()

    # Collect unique canonical SMILES from all files
    for smi_file in smi_files:
        if not os.path.isfile(smi_file):
            print(f"Warning: File {smi_file} not found, skipping.")
            continue
        with open(smi_file, 'r') as f:
            for line in f:
                tokens = line.strip().split()
                if tokens:
                    mol = Chem.MolFromSmiles(tokens[0])
                    if mol is not None:
                        can_smi = Chem.MolToSmiles(mol, canonical=True)
                        smiles_set.add(can_smi)

    # Convert to molecules and fingerprints
    mols = [Chem.MolFromSmiles(smi) for smi in smiles_set]
    fps = [AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048) for mol in mols]

    # Compute Tanimoto distances
    distances = [
        1.0 - DataStructs.TanimotoSimilarity(fp1, fp2)
        for fp1, fp2 in itertools.combinations(fps, 2)
    ]

    if distances:
        return np.mean(distances)
    else:
        print('no internal diversity is calculated')
        return 0.0


def calculate_qed(smiles):
    """Calculate QED (Quantitative Estimate of Drug-likeness) for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return QED.default(mol)
    except:
        return None

def calculate_sa_score(smiles):
    """Calculate SA (Synthetic Accessibility) score using sascorer.py"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        sa_score = calculateScore(mol)
        return sa_score
    except Exception as e:
        print(f"Error calculating SA score: {e}")
        return None

def calculate_molecular_weight(smiles):
    """Calculate molecular weight for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Descriptors.MolWt(mol)
    except:
        return None

def calculate_logp(smiles):
    """Calculate LogP for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Descriptors.MolLogP(mol)
    except:
        return None

def calculate_hbd(smiles):
    """Calculate number of hydrogen bond donors for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Descriptors.NumHDonors(mol)
    except:
        return None

def calculate_hba(smiles):
    """Calculate number of hydrogen bond acceptors for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Descriptors.NumHAcceptors(mol)
    except:
        return None

def calculate_rotatable_bonds(smiles):
    """Calculate number of rotatable bonds for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Descriptors.NumRotatableBonds(mol)
    except:
        return None

def calculate_tpsa(smiles):
    """Calculate Topological Polar Surface Area for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Descriptors.TPSA(mol)
    except:
        return None

def calculate_all_properties(smiles):
    """Calculate all molecular properties for a SMILES string."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        properties = {
            'qed': QED.default(mol),
            'sa_score': rdMolDescriptors.CalcSAScore(mol),
            'molecular_weight': Descriptors.MolWt(mol),
            'logp': Descriptors.MolLogP(mol),
            'hbd': Descriptors.NumHDonors(mol),
            'hba': Descriptors.NumHAcceptors(mol),
            'rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'tpsa': Descriptors.TPSA(mol)
        }
        return properties
    except:
        return None
    
def canonicalize_smiles(smiles_list):
    canonical = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            canonical_smi = Chem.MolToSmiles(mol, canonical=True)
            canonical.append(canonical_smi)
    return canonical

# def calculate_diversity_metrics(smiles_list):
#     """Calculate diversity metrics for a list of SMILES strings."""
#     if len(smiles_list) < 2:
#         return {
#             'unique_molecules': len(set(smiles_list)),
#             'total_molecules': len(smiles_list),
#             'diversity_ratio': 1.0 if len(smiles_list) == 1 else 0.0
#         }
    
#     unique_smiles = set(smiles_list)
#     total_count = len(smiles_list)
#     unique_count = len(unique_smiles)
#     diversity_ratio = unique_count / total_count
    
#     return {
#         'unique_molecules': unique_count,
#         'total_molecules': total_count,
#         'diversity_ratio': diversity_ratio
#     }

def process_smiles_list(smiles_list, show_progress=True):
    """
    Process a list of SMILES strings and calculate molecular properties.
    
    Parameters:
    -----------
    smiles_list : list
        List of SMILES strings
    show_progress : bool
        Whether to show progress updates
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame with SMILES and calculated properties
    """
    results = []
    valid_smiles = []
    
    for i, smiles in enumerate(smiles_list):
        if show_progress and i % 1000 == 0:
            print(f"Processed {i}/{len(smiles_list)} molecules...")
        
        # Calculate all properties
        qed = calculate_qed(smiles)
        sa_score = calculate_sa_score(smiles)
        mw = calculate_molecular_weight(smiles)
        logp = calculate_logp(smiles)
        hbd = calculate_hbd(smiles)
        hba = calculate_hba(smiles)
        rot_bonds = calculate_rotatable_bonds(smiles)
        tpsa = calculate_tpsa(smiles)
        
        # Only include molecules where we could calculate at least QED and SA score
        if qed is not None and sa_score is not None:
            # Rule of Five logic
            ro5_passes = sum([
                mw <= 500,
                logp <= 5,
                hbd <= 5,
                hba <= 10
            ])

            valid_smiles.append(smiles)
            results.append({
                'smiles': smiles,
                'qed': qed,
                'sa_score': sa_score,
                'molecular_weight': mw,
                'logp': logp,
                'hbd': hbd,
                'hba': hba,
                'rotatable_bonds': rot_bonds,
                'tpsa': tpsa,
                'ro5_passes': ro5_passes
            })
    
    if show_progress:
        print(f"Successfully processed {len(valid_smiles)} valid molecules out of {len(smiles_list)}")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    return df

def load_smiles_from_file(filename):
    """
    Load SMILES strings from a file.
    
    Parameters:
    -----------
    filename : str
        Path to the SMILES file
        
    Returns:
    --------
    list
        List of SMILES strings
    """
    with open(filename, 'r') as f:
        smiles_list = [line.strip() for line in f if line.strip()]
    return smiles_list

def get_summary_statistics(df):
    """
    Get summary statistics for a DataFrame of molecular properties.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with molecular properties
        
    Returns:
    --------
    dict
        Dictionary with summary statistics
    """
    if df.empty:
        return {}
    
    summary = {
        'total_molecules': len(df),
        'avg_qed': df['qed'].mean(),
        'std_qed': df['qed'].std(),
        'min_qed': df['qed'].min(),
        'max_qed': df['qed'].max(),
        'avg_sa_score': df['sa_score'].mean(),
        'std_sa_score': df['sa_score'].std(),
        'min_sa_score': df['sa_score'].min(),
        'max_sa_score': df['sa_score'].max(),
        'avg_molecular_weight': df['molecular_weight'].mean(),
        'avg_logp': df['logp'].mean(),
        'avg_hbd': df['hbd'].mean(),
        'avg_hba': df['hba'].mean(),
        'avg_rotatable_bonds': df['rotatable_bonds'].mean(),
        'avg_tpsa': df['tpsa'].mean(),
        'avg_ro5_passes': df['ro5_passes'].mean()
    }
    
    return summary 