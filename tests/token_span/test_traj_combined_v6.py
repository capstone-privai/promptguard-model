"""Models retrained on Trajectory-train-combined v6 (the fourth training set): data split and run settings."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def config(name):
    return yaml.safe_load((ROOT / f'configs/{name}.yaml').read_text())


def changed(a, b):
    assert a.keys() == b.keys()
    return {k for k in a if a[k] != b[k]}


def test_span_run_differs_from_the_v1_run_only_in_data_and_output():
    old, new = config('token-span-traj-combined-mmbert-base'), config('token-span-traj-combined-v6-mmbert-base')
    assert changed(old, new) == {'data_dir', 'output_dir'}
    assert new['data_dir'] == 'runs/data/span-traj-combined-v6'
    assert new['model_name'] == 'jhu-clsp/mmBERT-base' and new['epochs'] == 4 and new['seed'] == 110


def test_verifier_differs_from_the_v1_verifier_only_in_data_output_and_version():
    old, new = config('verifier-traj-combined-mmbert-small'), config('verifier-traj-combined-v6-mmbert-small')
    assert changed(old, new) == {'data_path', 'split_manifest', 'output_dir', 'model_version'}
    assert new['data_path'].startswith('runs/data/verifier-traj-combined-v6/')
    assert new['split_manifest'].startswith('runs/data/verifier-traj-combined-v6/')


def prep():
    sys.path.insert(0, str(ROOT / 'scripts'))
    spec = importlib.util.spec_from_file_location('prep_v6', ROOT / 'scripts/prepare_traj_combined_v6.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(prefix, group, text, spans):
    return dict(schema_version='secret-span-v1', synthetic=True, id=f'{prefix}:{group}:{text}', text=text, spans=spans,
                value_spans=spans, source='tool_output', language='mixed', family_id=f'{prefix}_{group}',
                template_id=f'{prefix}_{group}', origin=f'{prefix}:{group}', value_family=f'{prefix}_{group}',
                kind='positive' if spans else 'hard_negative')


secret = lambda a, b: [dict(start=a, end=b, secret_type='SECRET')]


def test_weak_value_groups_follow_their_creddata_group_test_included():
    p = prep()
    rows = [row('creddata_traj', 'g1', 'key = AAAA1111', secret(6, 14)),
            row('creddata_traj', 'g2', 'pass = BBBB', secret(7, 11)),
            row('creddata_weak_traj', 'g1', 'token: 1234', secret(7, 11)),
            row('creddata_weak_traj', 'g2', 'pwd = word12', secret(6, 12)),
            row('creddata_weak_traj', 'g9', 'secret: abc_12', secret(8, 14)),  # CredData has no g9
            row('noseyparker_traj', 'n1', 'tok: CCCC', secret(5, 9)),
            row('infra_config_traj', 'i1', 'db_password = DDDD', secret(14, 18))]
    earlier = {'creddata_traj_g1': 'test', 'creddata_traj_g2': 'validation', 'noseyparker_traj_n1': 'validation',
               'infra_config_traj_i1': 'train'}
    split, unit, mixed, weak_only = p.split_families(rows, earlier, 'seed')
    assert split['creddata_weak_traj_g1'] == 'test' and split['creddata_weak_traj_g2'] == 'validation'
    assert split['creddata_weak_traj_g9'] == 'train' and weak_only == ['creddata_weak_traj_g9']
    assert split['noseyparker_traj_n1'] == 'validation' and split['infra_config_traj_i1'] == 'train'
    assert mixed == {}


def test_novel_files_follow_a_linked_group_or_take_units_by_the_infra_rule():
    p = prep()
    rows = [row('creddata_traj', 'g1', 'key = AAAA1111', secret(6, 14)),
            row('novel_files_traj', 'f1', 'key = EEEE2222', secret(6, 14)),  # same template as g1
            row('novel_files_traj', 'f2', 'apiKey: FFFF', secret(8, 12))]
    split, unit, mixed, weak_only = p.split_families(rows, {'creddata_traj_g1': 'validation'}, 'seed')
    assert split['novel_files_traj_f1'] == 'validation'
    assert split['novel_files_traj_f2'] in ('train', 'validation')


def test_a_unit_linking_two_fixed_splits_keeps_each_groups_split_and_is_counted():
    p = prep()
    rows = [row('creddata_traj', 'c1', 'key = AAAA1111', secret(6, 14)), row('infra_config_traj', 'i1', 'key = BBBB2222', secret(6, 14))]
    split, unit, mixed, weak_only = p.split_families(rows, {'creddata_traj_c1': 'test', 'infra_config_traj_i1': 'train'}, 'seed')
    assert split == {'creddata_traj_c1': 'test', 'infra_config_traj_i1': 'train'}
    assert list(mixed.values()) == [['test', 'train']]


def test_an_earlier_source_group_missing_from_the_v1_split_stops_the_build():
    p = prep()
    with pytest.raises(ValueError, match='not in the v1 split'):
        p.split_families([row('infra_config_traj', 'i9', 'pw: X1234567', secret(4, 12))], {}, 'seed')


def test_row_id_prefixes_cover_the_five_sources():
    p = prep()
    assert set(p.SOURCES.values()) == {'creddata_traj', 'noseyparker_traj', 'infra_config_traj', 'creddata_weak_traj',
                                       'novel_files_traj'}
    assert p.prefix_of_family('creddata_weak_traj_creddata-component-1') == 'creddata_weak_traj'
    assert p.prefix_of_family('creddata_traj_creddata-component-1') == 'creddata_traj'


@pytest.mark.parametrize('script', ['colab_v6_all.sh', 'colab_prepare_traj_combined_v6.sh'])
def test_colab_scripts_parse(script):
    subprocess.run(['bash', '-n', str(ROOT / 'scripts' / script)], check=True)


def test_v6_names_map_to_the_new_configs():
    out = subprocess.run(['bash', '-c', 'eval "$(sed -n "/^run_name()/,/^config_of()/p" scripts/colab_token_span.sh)"; '
                          'config_of v6-mmbert-base; config_of tc-mmbert-base'], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ['configs/token-span-traj-combined-v6-mmbert-base.yaml', 'configs/token-span-traj-combined-mmbert-base.yaml']
    assert all((ROOT / c).exists() for c in out)
    assert (ROOT / 'configs/verifier-traj-combined-v6-mmbert-small.yaml').exists()


def test_the_v6_chain_never_points_at_v1_outputs():
    text = (ROOT / 'scripts/colab_v6_all.sh').read_text()
    body = text[text.index('set -uo pipefail'):]
    for v1 in ('publish-tc', 'traj-combined-mmbert', 'span-traj-combined-v1', 'verifier-traj-combined-v1', ' tc-'):
        assert v1 not in body
