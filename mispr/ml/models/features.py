"""Featurizers that turn the chemical contexts of ``mispr.ml.utilities.context`` into fixed-length numeric vectors for classic ML estimators.

Every ``*_features`` function returns a 1-D ``numpy`` array, except
``atom_features`` which returns one row per atom (for per-atom targets such
as ESP charges). Feature lengths depend only on ``n_bits``, so train and
predict see the same layout.
"""

import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "RDKit is required by mispr.ml.models; install it with `pip install mispr[chem]`"
    ) from e

# elements seen in MISPR electrolyte/fragment chemistry; anything else -> "other"
ELEMENTS = ["H", "Li", "B", "C", "N", "O", "F", "Na", "Mg", "P", "S", "Cl", "K", "Ca", "Zn", "Br", "I"]
N_ELEMENTS = len(ELEMENTS) + 1  # +1 for "other"
N_GLOBAL = 9  # charge, multiplicity, n_atoms, n_bonds, molwt, rotatable, tpsa, n_rings, frac_sp3


def _mol_descriptors(ctx):
    """Global scalar descriptors of a ``MolContext`` (length ``N_GLOBAL``)."""
    rdmol = ctx.rdmol
    return np.array(
        [
            ctx.charge,
            ctx.multiplicity,
            len(ctx.atoms),
            len(ctx.bonds),
            Descriptors.MolWt(rdmol) / 1000.0,
            Descriptors.NumRotatableBonds(rdmol),
            Descriptors.TPSA(rdmol) / 100.0,
            rdMolDescriptors.CalcNumRings(rdmol),
            rdMolDescriptors.CalcFractionCSP3(rdmol),
        ]
    )


def _fingerprint(rdmol, n_bits):
    generator = GetMorganGenerator(radius=2, fpSize=n_bits)
    return np.array(generator.GetFingerprintAsNumPy(rdmol), dtype=float)


def mol_features(ctx, n_bits=2048):
    """Fingerprint + global descriptors of a ``MolContext`` (length ``n_bits + N_GLOBAL``)."""
    return np.concatenate([_fingerprint(ctx.rdmol, n_bits), _mol_descriptors(ctx)])


def atom_features(ctx, n_bits=2048):
    """One row per atom: one-hot element + local RDKit properties + global descriptors.

    Returns:
        np.ndarray: ``(n_atoms, N_ELEMENTS + 7 + N_GLOBAL)``.
    """
    global_desc = _mol_descriptors(ctx)
    rows = []
    for atom in ctx.rdmol.GetAtoms():
        one_hot = np.zeros(N_ELEMENTS)
        symbol = atom.GetSymbol()
        one_hot[ELEMENTS.index(symbol) if symbol in ELEMENTS else N_ELEMENTS - 1] = 1.0
        local = np.array(
            [
                atom.GetAtomicNum() / 100.0,
                atom.GetDegree(),
                atom.GetTotalNumHs(),
                atom.GetFormalCharge(),
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
                atom.GetNumRadicalElectrons(),
            ]
        )
        rows.append(np.concatenate([one_hot, local, global_desc]))
    return np.array(rows)


def _bond_features(ctx):
    """Bond order, aromaticity, ring membership and 3D length of ``ctx.bond``."""
    i, j = ctx.bond
    order, aromatic, ring = next(
        (o, a, r) for a0, b0, o, a, r in ctx.mol.bonds if {a0, b0} == {i, j}
    )
    length = np.linalg.norm(ctx.mol.coords[i] - ctx.mol.coords[j])
    return np.array([order, float(aromatic), float(ring), length])


def _fragment_summary(ctx):
    """charge, multiplicity, size of a fragment ``MolContext``."""
    return np.array([ctx.charge, ctx.multiplicity, len(ctx.atoms)])


def context_features(ctx, n_bits=2048):
    """Single feature vector for any prediction context.

    - ``MolContext``: molecule vector.
    - ``BondContext`` (BDE): molecule + broken bond + both fragments (zero-padded).
    - ``PairContext`` (binding energy): both molecules + linking site/bond order.
    - ``RedoxStepContext`` (IP/EA): reference molecule + start/end electronic states.
    """
    from mispr.ml.utilities.context import (
        MolContext,
        BondContext,
        PairContext,
        RedoxStepContext,
    )

    if isinstance(ctx, MolContext):
        return mol_features(ctx, n_bits)
    if isinstance(ctx, BondContext):
        frag = np.zeros(6)
        for k, fragment in enumerate(ctx.fragments[:2]):
            frag[3 * k : 3 * k + 3] = _fragment_summary(fragment)
        return np.concatenate([mol_features(ctx.mol, n_bits), _bond_features(ctx), frag])
    if isinstance(ctx, PairContext):
        ptable = Chem.GetPeriodicTable()
        site = np.array(
            [
                ptable.GetAtomicNumber(ctx.mol_a.atoms[ctx.site_a][1]) / 100.0,
                ptable.GetAtomicNumber(ctx.mol_b.atoms[ctx.site_b][1]) / 100.0,
                ctx.bond_order,
            ]
        )
        return np.concatenate(
            [mol_features(ctx.mol_a, n_bits), mol_features(ctx.mol_b, n_bits), site]
        )
    if isinstance(ctx, RedoxStepContext):
        step = np.array(
            [
                ctx.start.charge,
                ctx.start.multiplicity,
                ctx.end.charge,
                ctx.end.multiplicity,
                ctx.end.charge - ctx.start.charge,
                float(ctx.process == "oxidation"),
                float(ctx.phase == "solution"),
                float(ctx.vertical),
            ]
        )
        return np.concatenate([mol_features(ctx.start, n_bits), step])
    raise TypeError(f"unsupported context type: {type(ctx).__name__}")
