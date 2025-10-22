from rdkit import Chem
import numpy as np
from typing import List, Optional

class SimpleVocabularyTokenizer:
    def __init__(self, vocab_file: str):
        """Initialize tokenizer with vocabulary from file.
        
        Args:
            vocab_file: Path to vocabulary file with one token per line
        """
        with open(vocab_file, 'r') as f:
            vocs = f.read().splitlines()
        
        # Sort vocabulary by length (longer tokens first)
        vocs = sorted(list(vocs), key=lambda x: len(x), reverse=True)
        vocs_with_specials = ['<padding>', '<start>', '<end>'] + vocs
        
        self.voc_lens = sorted([len(voc) for voc in vocs], reverse=True)
        self.min_voc_len = min(self.voc_lens)
        self.voc2tok = {voc: tok for tok, voc in enumerate(vocs_with_specials)}
        
    def tokenize(self, string: str) -> List[int]:
        """Tokenize a SMILES string into token indices.
        
        Args:
            string: Input SMILES string
            
        Returns:
            List of token indices including start and end tokens
        """
        tokens = [1]  # Start token
        remaining = string
        
        while remaining:
            matched = False
            for length in self.voc_lens:
                if remaining[:length] in self.voc2tok:
                    tokens.append(self.voc2tok[remaining[:length]])
                    remaining = remaining[length:]
                    matched = True
                    break
            
            if not matched:
                raise ValueError(f"Could not tokenize remaining string: {remaining}")
                
        tokens.append(2)  # End token
        return tokens

def sdf_to_tokens(sdf_path: str, vocab_path: str) -> Optional[List[int]]:
    """Convert a single molecule SDF file to tokenized canonical SMILES.
    
    Args:
        sdf_path: Path to input SDF file
        vocab_path: Path to vocabulary file
        
    Returns:
        List of token indices if successful, None if conversion fails
    """
    try:
        # Read SDF file
        mol = Chem.SDMolSupplier(sdf_path)[0]
        if mol is None:
            print("Failed to read molecule from SDF file")
            return None
            
        # Convert to canonical SMILES
        can_smiles = Chem.MolToSmiles(mol, canonical=True)
        
        # Tokenize
        tokenizer = SimpleVocabularyTokenizer(vocab_path)
        tokens = tokenizer.tokenize(can_smiles)
        
        return tokens
        
    except Exception as e:
        print(f"Error processing SDF file: {e}")
        return None

if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) != 3:
        print("Usage: python sdf_to_tokens.py <sdf_file> <vocab_file>")
        sys.exit(1)
        
    sdf_file = sys.argv[1]
    vocab_file = sys.argv[2]
    
    tokens = sdf_to_tokens(sdf_file, vocab_file)
    if tokens is not None:
        print("Tokens:", tokens) 