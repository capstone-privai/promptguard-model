"""Trajectory-train-combined v6, the team's fourth training set: span rows for the span mmBERT-base and verifier
mmBERT-small retrained on it.

  PYTHONPATH=src python scripts/prepare_traj_combined_v6.py --src Trajectory-train-combined-v6/ \
      [--earlier runs/data/span-traj-combined-v1] [--out runs/data/span-traj-combined-v6]

v6 (from the team, not in Git) keeps the three v1 sources, relabelled with label policy A (a literal in a credential
slot is a secret even when weak; one-character values, auth scheme names and `x-oauth-basic` are not), and adds two:
CredData weak values (Claude Code runs on the CredData train files with weak values in the credential slots; the same
meta.group_id components as CredData) and novel files (25 file kinds no other source has; one group per file).

Split (the team's TRAINING.md):
- CredData, NoseyParker and infra-config groups keep the split they had in runs/data/span-traj-combined-v1 (fingerprint
  13796746..., built by scripts/prepare_traj_combined.py). Only the labels changed. The CredData test groups stay a
  hold-out that no model trains on.
- A CredData weak-value group takes the split of the CredData group with the same meta.group_id, test included, so the
  same original file never sits in two splits. A weak-value group that CredData does not have stays in train.
- Novel files are split like infra-config: groups whose rows with spans share a text or canonical template form one
  unit; a unit with more than 3% of the novel-files gold stays in train; validation takes units in seeded hash order
  until it holds 10% of the novel-files gold.
- Rows of all sources are linked by text and canonical template, as in v1. A unit that links groups with different
  fixed splits keeps each group's own split (the team's group rule comes first) and is counted in the manifest.

One row per prompt, instructions and tool_output item (tool_input is not scanned). Nothing is dropped. Row ID prefixes:
creddata_traj, noseyparker_traj, infra_config_traj (as in v1), creddata_weak_traj and novel_files_traj (new).

Writes train / validation / test.jsonl, validation_<source>.jsonl and manifest.json. Values look like real
credentials: the output goes under runs/ and is never committed.
"""
import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_context_v11 import team_rows, composition
from prepare_traj_combined import assign, overlap
from privai_model.io import write_json, write_jsonl
from privai_model.ml_span.schema import load, digest, group_keys

FILES = ('sessions_train.jsonl', 'gold_train.jsonl', 'labels_train.jsonl', 'manifest.json', 'README.md', 'TRAINING.md')
EXPECTED_SHA256 = {
    'sessions_train.jsonl': '2b2db0d77a70b5025d39dbbf67d33501f90d9fcf3857f4b6303a84ff6a7bb245',
    'gold_train.jsonl': '7a0890a89bb61a0a4cc6d12279c3544bf94d5675a25c15d96323a86d7c87733c',
    'labels_train.jsonl': 'f94bb4d8ac58b5b28dcce80e809cb604c2bb22225c7b2983dfe66c18372a5c4e',
    'manifest.json': '7401f9d5deec7393ca627e5f0944d6cb44ec143438626fa13c3ff8c0ef0f0832',
    'README.md': 'b5a3092d7e48294e0770388adb950c498f1d8adeb84bb344b6967ec85e69cd11',
    'TRAINING.md': 'f321b85c0535b7d44854f7fe30511dcc07a72782156ce851fd1fb8c4c5cd238d',
}
EARLIER_FINGERPRINT = '137967461711ccd1a23b3351001b8c308af6db790b3b2c451c6953714cce91cf'
SOURCES = {  # meta.source -> row ID prefix
    'creddata-derived-agent-pilot': 'creddata_traj',
    'noseyparker-derived-agent': 'noseyparker_traj',
    'infra-config-derived-agent': 'infra_config_traj',
    'creddata-weak-derived-agent': 'creddata_weak_traj',
    'novel-files-derived-agent': 'novel_files_traj',
}
EARLIER = ('creddata_traj', 'noseyparker_traj', 'infra_config_traj')
WEAK, CREDDATA, NOVEL = 'creddata_weak_traj', 'creddata_traj', 'novel_files_traj'
SPLITS = ('train', 'validation', 'test')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prefix_of_family(family):
    return next(p for p in sorted(SOURCES.values(), key=len, reverse=True) if family.startswith(p + '_'))


def split_by_source(src, tmp):
    """Cut the combined files by meta.source, line for line, and build each source's rows with team_rows (the row
    builder every earlier trajectory split used)."""
    names = FILES[:3]
    prefix_of, outs = {}, {}
    for prefix in SOURCES.values():
        (tmp / prefix).mkdir()
        outs[prefix] = {n: open(tmp / prefix / n, 'w', encoding='utf-8') for n in names}
    try:
        with open(src / 'sessions_train.jsonl', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    session = json.loads(line)
                    prefix = prefix_of[session['session_id']] = SOURCES[session['meta']['source']]
                    outs[prefix]['sessions_train.jsonl'].write(line if line.endswith('\n') else line + '\n')
        for name in names[1:]:
            with open(src / name, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        outs[prefix_of[json.loads(line)['session_id']]][name].write(line if line.endswith('\n') else line + '\n')
    finally:
        for files in outs.values():
            for f in files.values():
                f.close()
    return {p: team_rows(tmp / p / names[0], tmp / p / names[1], tmp / p / names[2], p) for p in SOURCES.values()}


def linked_units(rows):
    """{family: unit}: families whose rows with spans share a text or canonical template are one unit, across sources."""
    parent = {r['family_id']: r['family_id'] for r in rows}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    owner = {}
    for r in rows:
        if not r['spans']:
            continue
        for key in group_keys(r):
            if key[0] in ('text', 'canonical_template'):
                a, b = find(owner.setdefault(key, r['family_id'])), find(r['family_id'])
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return {g: find(g) for g in parent}


def fixed_splits(families, earlier_split):
    """{family: split} for the families the group rule decides, and the weak-value groups CredData does not have."""
    fixed, weak_only = {}, []
    for f in families:
        prefix = prefix_of_family(f)
        if prefix in EARLIER:
            if f not in earlier_split:
                raise ValueError(f'{f} is not in the v1 split')
            fixed[f] = earlier_split[f]
        elif prefix == WEAK:
            twin = CREDDATA + f[len(WEAK):]
            if twin in earlier_split:
                fixed[f] = earlier_split[twin]
            else:
                fixed[f] = 'train'
                weak_only.append(f)
    return fixed, weak_only


def split_families(rows, earlier_split, seed):
    """{family: split}, the units, the linked units whose fixed groups disagree, and the weak-only groups."""
    unit_of = linked_units(rows)
    fixed, weak_only = fixed_splits(unit_of, earlier_split)
    unit_fixed = {}
    for f, s in fixed.items():
        unit_fixed.setdefault(unit_of[f], set()).add(s)
    mixed = {u: sorted(s) for u, s in unit_fixed.items() if len(s) > 1}
    gold = Counter()
    for r in rows:
        u = unit_of[r['family_id']]
        if u not in unit_fixed:
            gold[u] += len(r['spans'])
    for u, f in ((unit_of[f], f) for f in unit_of if f not in fixed):
        if u in unit_fixed and prefix_of_family(f) != NOVEL:
            raise ValueError(f'{f}: an unexpected free group')
    free = assign(gold, seed)
    split_of = {}
    for f, u in unit_of.items():
        if f in fixed:
            split_of[f] = fixed[f]
        elif u in unit_fixed:  # a novel-files group linked to fixed groups: their split, train if they disagree
            s = unit_fixed[u]
            split_of[f] = next(iter(s)) if len(s) == 1 else 'train'
        else:
            split_of[f] = free[u]
    return split_of, unit_of, mixed, weak_only


def check_source(src):
    for name, sha in EXPECTED_SHA256.items():
        if sha256(src / name) != sha:
            raise ValueError(f'{name} differs from Trajectory-train-combined-v6 (SHA256SUMS)')


def earlier_families(earlier_dir):
    earlier = {name: load(earlier_dir / f'{name}.jsonl') for name in SPLITS}
    if digest(json.dumps(earlier, sort_keys=True)) != EARLIER_FINGERPRINT:
        raise ValueError(f'{earlier_dir} is not the Trajectory-train-combined v1 split the v5 models used')
    split = {}
    for name, rows in earlier.items():
        for r in rows:
            if split.setdefault(r['family_id'], name) != name:
                raise ValueError(f"{r['family_id']} is in two v1 splits")
    return split


def build(src, earlier_split, seed):
    with tempfile.TemporaryDirectory() as tmp:
        by_source = split_by_source(src, Path(tmp))
    rows = [r for rs in by_source.values() for r in rs]
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate row IDs')
    split_of, unit_of, mixed, weak_only = split_families(rows, earlier_split, seed)
    splits = {name: [r for r in rows if split_of[r['family_id']] == name] for name in SPLITS}
    return splits, split_of, unit_of, mixed, weak_only


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True, help='Trajectory-train-combined-v6 folder')
    p.add_argument('--earlier', default=str(ROOT / 'runs/data/span-traj-combined-v1'))
    p.add_argument('--out', default=str(ROOT / 'runs/data/span-traj-combined-v6'))
    p.add_argument('--seed', default='trajectory-train-combined-v6')
    args = p.parse_args()
    src, earlier_dir, out = Path(args.src), Path(args.earlier), Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    check_source(src)
    earlier_split = earlier_families(earlier_dir)
    splits, split_of, unit_of, mixed, weak_only = build(src, earlier_split, args.seed)
    positive_text = lambda r: [digest(r['text'])] if r['spans'] else []
    values = lambda r: [digest(r['text'][s['start']:s['end']]) for s in r['spans']]
    novel = [f for f in split_of if f.startswith(NOVEL + '_')]
    out.mkdir(parents=True)
    for name, split in splits.items():
        write_jsonl(out / f'{name}.jsonl', split)
    for prefix in SOURCES.values():
        write_jsonl(out / f'validation_{prefix}.jsonl', [r for r in splits['validation'] if r['id'].startswith(prefix + ':')])
    manifest = dict(
        source=dict(files={name: EXPECTED_SHA256[name] for name in FILES},
                    version=json.loads((src / 'manifest.json').read_text())['version']),
        earlier=dict(data=str(earlier_dir), fingerprint=EARLIER_FINGERPRINT,
                     note='CredData, NoseyParker and infra-config groups keep their v1 split; only the labels are new'),
        rule=('CredData, NoseyParker, infra-config: v1 split. CredData weak values: the split of the CredData group with '
              'the same meta.group_id (test included); groups CredData does not have stay in train. Novel files: by '
              'group; groups whose rows with spans share a text or canonical template are one unit across sources; '
              'units over 3% of the novel-files gold stay in train; validation takes units in seeded hash order until '
              'it holds 10% of the novel-files gold. A unit linking groups with different fixed splits keeps each '
              "group's own split."),
        seed=args.seed,
        weak_groups_not_in_creddata=sorted(weak_only),
        units_linking_different_splits=dict(count=len(mixed), splits=dict(Counter('+'.join(s) for s in mixed.values()))),
        novel_files=dict(groups=len(novel), units=len({unit_of[f] for f in novel}),
                         by_split=dict(Counter(split_of[f] for f in novel))),
        composition={name: composition(split) for name, split in splits.items()},
        by_source={prefix: {name: composition([r for r in split if r['id'].startswith(prefix + ':')])
                            for name, split in splits.items()} for prefix in SOURCES.values()},
        # Reported, not removed: boilerplate (system prompt blocks, tool messages) recurs in every split.
        shared_positive_texts=overlap(splits, positive_text), shared_secret_values=overlap(splits, values),
        fingerprint=digest(json.dumps(splits, sort_keys=True)),
        notice=('Trajectory-train-combined v6 (CredData, NoseyParker, infra-config, CredData weak values, novel files; '
                'label policy A). Earlier sources keep the v1 split; weak values follow their CredData group; novel '
                'files are split by group into train and validation. Test is the earlier CredData test groups and their '
                'weak-value copies, and is not scored for these models. Contains realistic fake credentials and possibly '
                'unlabelled real ones; do not commit.'))
    write_json(out / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('composition', 'weak_groups_not_in_creddata', 'units_linking_different_splits',
                                                'novel_files', 'shared_positive_texts', 'shared_secret_values',
                                                'fingerprint')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
