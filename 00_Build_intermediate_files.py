"""Build the files of Data/Intermediate_files/ that follow from the LINCS metadata.

    python 00_Build_intermediate_files.py

Writes Data/Intermediate_files/pert_id2moa.pkl: for every compound with an annotated mechanism of action, the
mechanisms listed for it in Data/Metadata/compoundinfo_beta.txt, in the order the file lists them (one compound has
several rows when it has several targets, and the `moa` field itself holds several mechanisms separated by '|').

The other files of that folder come from sources outside LINCS and are not rebuilt here; README, Data availability,
says what each one holds and where it comes from.
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

COMPOUNDINFO = Path('Data/Metadata/compoundinfo_beta.txt')
TARGET = Path('Data/Intermediate_files/pert_id2moa.pkl')


def mechanisms(values) -> list:
    """The mechanisms of one compound, in the order its rows list them, without repeats."""
    out = []
    for value in values:
        for mechanism in str(value).split('|'):
            if mechanism and mechanism not in out:
                out.append(mechanism)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compoundinfo', default=str(COMPOUNDINFO))
    parser.add_argument('--output', default=str(TARGET))
    args = parser.parse_args()

    info = pd.read_csv(args.compoundinfo, sep='\t', dtype=str).fillna('')
    annotated = info[info['moa'] != '']
    pert_id2moa = annotated.groupby('pert_id')['moa'].apply(mechanisms).to_dict()

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, 'wb') as handle:
        pickle.dump(pert_id2moa, handle)
    print(f'{len(pert_id2moa):,} compounds with a mechanism, '
          f'{sum(len(v) for v in pert_id2moa.values()):,} mechanisms in all -> {target}')


if __name__ == '__main__':
    main()
