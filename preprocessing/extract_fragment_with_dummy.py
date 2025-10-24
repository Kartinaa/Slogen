#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from rdkit import Chem
from rdkit.Chem import AllChem

def load_ligand_3d_sdf(sdf_path):
    suppl = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
    mols = [m for m in suppl if m is not None]
    if not mols:
        raise ValueError(f"Failed to read ligand from: {sdf_path}")
    mol = mols[0]
    if mol.GetNumConformers() == 0:
        raise ValueError("Ligand SDF has no 3D conformer.")
    return mol

def get_star_and_neighbor_idx(query_mol):
    star_atoms = [a.GetIdx() for a in query_mol.GetAtoms() if a.GetAtomicNum() == 0]  # '*' or [*] => atomicNum 0
    if len(star_atoms) != 1:
        raise ValueError(f"SMILES must contain exactly one '*' attachment point, got {len(star_atoms)}.")
    star = star_atoms[0]
    nbrs = list(query_mol.GetAtomWithIdx(star).GetNeighbors())
    if len(nbrs) != 1:
        raise ValueError("The '*' atom must have exactly one neighbor in the SMILES (defines the connection point).")
    neighbor = nbrs[0].GetIdx()
    # bond type between star and neighbor (to reproduce later)
    bond = query_mol.GetBondBetweenAtoms(star, neighbor)
    btype = bond.GetBondType() if bond is not None else Chem.BondType.SINGLE
    return star, neighbor, btype

def build_submol_from_keep_atoms(orig_mol, keep_atom_idxs):
    """Rebuild a molecule by copying only atoms in keep_atom_idxs (set), preserving coordinates and bonds among them."""
    keep = set(keep_atom_idxs)
    conf = orig_mol.GetConformer()

    rw = Chem.RWMol()
    old2new = {}

    # add atoms
    for old_idx in sorted(keep):
        a = orig_mol.GetAtomWithIdx(old_idx)
        na = Chem.Atom(a.GetAtomicNum())
        # copy basic props
        na.SetFormalCharge(a.GetFormalCharge())
        na.SetChiralTag(a.GetChiralTag())
        na.SetIsAromatic(a.GetIsAromatic())
        new_idx = rw.AddAtom(na)
        old2new[old_idx] = new_idx

    # add bonds that are fully inside keep
    for b in orig_mol.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        if i in keep and j in keep:
            rw.AddBond(old2new[i], old2new[j], b.GetBondType())

    sub = rw.GetMol()
    sub.UpdatePropertyCache(strict=False)

    # add conformer
    new_conf = Chem.Conformer(sub.GetNumAtoms())
    for old_idx, new_idx in old2new.items():
        pos = conf.GetAtomPosition(old_idx)
        new_conf.SetAtomPosition(new_idx, pos)
    sub.AddConformer(new_conf, assignId=True)

    # kekulize/aromatic flags handled by sanitize if needed
    Chem.SanitizeMol(sub)
    return sub, old2new

def main():
    ap = argparse.ArgumentParser(description="Keep SMILES-matched fragment from 3D ligand and attach a dummy atom at the connection point.")
    ap.add_argument("--ligand_sdf", required=True, help="Input 3D ligand SDF.")
    ap.add_argument("--smiles", required=True, help="SMILES with '*' marking the external connection point, e.g., '*c1cccc(N)1'.")
    ap.add_argument("--out_sdf", required=True, help="Output 3D SDF of the retained fragment with a dummy atom.")
    ap.add_argument("--match_index", type=int, default=0, help="If multiple matches, choose which one (0-based).")
    args = ap.parse_args()

    # 1) load molecules
    # protein is currently not used; kept for future geometry checks
    ligand = load_ligand_3d_sdf(args.ligand_sdf)

    # 2) parse query with '*'
    try:
        query = Chem.MolFromSmiles(args.smiles, sanitize=True)
    except Exception as e:
        raise ValueError(f"Failed to parse SMILES: {args.smiles}") from e
    if query is None:
        raise ValueError(f"Failed to parse SMILES: {args.smiles}")

    star_q, nbr_q, star_btype = get_star_and_neighbor_idx(query)

    # 3) Create fragment without dummy atom for matching
    fragment_mol = Chem.RWMol(query)
    for atom in fragment_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:  # Remove dummy atom
            fragment_mol.RemoveAtom(atom.GetIdx())
            break
    fragment_mol = fragment_mol.GetMol()
    
    print(f"Fragment SMILES (without dummy): {Chem.MolToSmiles(fragment_mol)}")
    
    # 4) Use fragment without dummy atom for substructure matching
    matches = ligand.GetSubstructMatches(fragment_mol, useChirality=True)
    if not matches:
        # try without chirality as a fallback
        print("No substructure match found in ligand for the fragment (without '*') considering chirality.")
        matches = ligand.GetSubstructMatches(fragment_mol, useChirality=False)
    if not matches:
        raise ValueError("No substructure match found in ligand for the fragment (without '*').")

    if args.match_index < 0 or args.match_index >= len(matches):
        raise ValueError(f"match_index {args.match_index} is out of range (found {len(matches)} matches).")

    match = matches[args.match_index]  # tuple of ligand atom indices corresponding to fragment atom order

    # 5) Find the connection atom in the fragment
    # The connection atom is the one that was connected to * in the original query
    connection_atom_in_fragment = None
    
    # Create a mapping from original query atoms to fragment atoms
    query_to_fragment = {}
    fragment_idx = 0
    for query_idx in range(query.GetNumAtoms()):
        if query_idx != star_q:  # Skip the dummy atom
            query_to_fragment[query_idx] = fragment_idx
            fragment_idx += 1
    
    # Find the connection atom in the fragment
    if nbr_q in query_to_fragment:
        connection_atom_in_fragment = query_to_fragment[nbr_q]
    else:
        raise ValueError("Could not find connection atom in fragment mapping.")
    
    # Map the connection atom from fragment to ligand
    nbr_lig = match[connection_atom_in_fragment]
    
    # 6) we keep all atoms that are matched by the fragment
    keep_atom_idxs = list(match)

    # 5) rebuild submol from kept atoms (preserve coordinates)
    submol, old2new = build_submol_from_keep_atoms(ligand, keep_atom_idxs)

    # 7) add a dummy atom at origin (0,0,0) and connect it to the neighbor
    #    - dummy position = origin (0,0,0)
    #    - bond type = single bond (fallback)
    # find new index of the neighbor (it must be in kept set)
    if nbr_lig not in old2new:
        raise RuntimeError("Neighbor atom (connection site) was not kept; unexpected.")
    new_nbr_idx = old2new[nbr_lig]

    rw = Chem.RWMol(submol)
    dummy = Chem.Atom(0)  # atomic number 0 => [*]
    dummy_idx = rw.AddAtom(dummy)

    # Create a new conformer with the correct number of atoms (including the new dummy atom)
    new_conf = Chem.Conformer(rw.GetMol().GetNumAtoms())
    
    # Copy coordinates from the original conformer
    if submol.GetNumConformers() > 0:
        old_conf = submol.GetConformer()
        for i in range(submol.GetNumAtoms()):
            pos = old_conf.GetAtomPosition(i)
            new_conf.SetAtomPosition(i, pos)
    
    # Set dummy atom position to origin (0,0,0)
    from rdkit.Geometry import Point3D
    origin = Point3D(0.0, 0.0, 0.0)
    new_conf.SetAtomPosition(dummy_idx, origin)
    
    # Add the new conformer to the molecule
    rw.GetMol().AddConformer(new_conf, assignId=True)

    # Use single bond for dummy atom connection
    btype = Chem.BondType.SINGLE

    rw.AddBond(dummy_idx, new_nbr_idx, btype)

    outmol = rw.GetMol()
    outmol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(outmol)

    # 7) write SDF (retain hydrogens as in submol)
    w = Chem.SDWriter(args.out_sdf)
    w.write(outmol)
    w.close()

    print(f"Done. Wrote: {args.out_sdf}")

if __name__ == "__main__":
    main()
