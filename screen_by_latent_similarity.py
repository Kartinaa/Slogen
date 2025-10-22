import os
import argparse
import numpy as np
from tqdm import tqdm
from TransformerVAE.encode_smiles import SMILESEncoder
from TransformerVAE.sdf_to_tokens import SimpleVocabularyTokenizer

def cosine_similarity(vec1, vec2):
    vec1 = np.asarray(vec1)
    vec2 = np.asarray(vec2)
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def parse_args():
    parser = argparse.ArgumentParser(description="Screen SMILES by cosine similarity to a reference latent vector produced by TransformerVAE.")
    parser.add_argument("--smi-file", required=True, help="Path to input .smi file (SMILES [name])")
    parser.add_argument("--vocab-file", help="Path to vocabulary file for tokenizer", default="TransformerVAE/data/smiles_vocs.txt")
    parser.add_argument("--latent-path", required=True, help="Path to .npy file containing reference latent mu vector")
    parser.add_argument("--output-smi", required=True, help="Path to output .smi file for top results")
    parser.add_argument("--top-n", type=int, default=10000, help="Number of top molecules to write (default: 10000)")
    parser.add_argument("--print-top-k", type=int, default=10, help="Also print top-K entries with similarities to stdout (default: 0)")
    return parser.parse_args()

def main(args):
    smi_file = args.smi_file
    vocab_file = args.vocab_file
    latent_path = args.latent_path
    output_smi = args.output_smi
    
    # Load reference latent vector
    ref_mu = np.load(latent_path)
    if ref_mu.ndim > 1:
        print(f"ref_mu has {ref_mu.ndim} dimensions, taking the first one")
        ref_mu = ref_mu[0]
    
    # Initialize encoder and tokenizer
    encoder = SMILESEncoder()
    tokenizer = SimpleVocabularyTokenizer(vocab_file)
    
    # Read SMILES and names
    smiles_list = []
    names_list = []
    with open(smi_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            smiles = parts[0]
            name = parts[1] if len(parts) > 1 else ""
            smiles_list.append(smiles)
            names_list.append(name)
    
    similarities = []
    valid_indices = []
    for i, smi in tqdm(list(enumerate(smiles_list)), desc="Encoding SMILES one by one"):
        try:
            tokens = tokenizer.tokenize(smi)
            if isinstance(tokens, np.ndarray):
                tokens = tokens.tolist()
            mu, _ = encoder.encode_smiles(tokens)
            sim = cosine_similarity(mu, ref_mu)
            similarities.append(sim)
            valid_indices.append(i)
        except Exception as e:
            print(f"Failed to process SMILES {smi}: {e}")
            continue
    
    # Remove duplicates: keep only the first occurrence
    seen = set()
    unique_smiles = []
    unique_names = []
    unique_similarities = []
    for smi, name, sim in zip(smiles_list, names_list, similarities):
        if smi not in seen:
            seen.add(smi)
            unique_smiles.append(smi)
            unique_names.append(name)
            unique_similarities.append(sim)

    # Sort and select top 10,000
    top_n = args.top_n
    if len(unique_similarities) < top_n:
        top_n = len(unique_similarities)
    top_indices = np.argsort(unique_similarities)[-top_n:][::-1]
    
    # Write top molecules to new .smi file
    with open(output_smi, 'w') as fout:
        for idx in top_indices:
            fout.write(f"{unique_smiles[idx]} {unique_names[idx]}\n")
    print(f"Top {top_n} molecules written to {output_smi}")

    # Optionally print top-K to stdout
    if args.print_top_k and args.print_top_k > 0:
        k = min(args.print_top_k, len(top_indices))
        print(f"Top {k} entries (SMILES name similarity):")
        for idx in top_indices[:k]:
            print(f"{unique_smiles[idx]} {unique_names[idx]} {unique_similarities[idx]:.6f}")

if __name__ == "__main__":
    args = parse_args()
    main(args) 