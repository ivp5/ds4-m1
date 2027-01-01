"""Export the portable inputs to a local comparison, omitting host paths."""
import argparse
import json
from pathlib import Path

from integrity import digest, load_frozen


def receipt(root):
    data = load_frozen(root)
    here = Path(__file__).parent
    agents = {}
    for role in ('stock', 'edited'):
        value = data[role]
        agents[role] = {'commit': value['commit'], 'sha256': value['sha256'],
                        'helpers': {k: v['sha256'] for k, v in value['helpers'].items()}}
    tasks = []
    for case in data['tasks']:
        directory = here/'cases'/case['id']
        recipe = directory/'case.json'
        if any(case[k] != v for k, v in json.loads(recipe.read_text()).items()):
            raise ValueError('changed case recipe')
        for name, sha in case['input_sha256'].items():
            if digest(directory/name) != sha:
                raise ValueError('changed case input')
        tasks.append({'id': case['id'], 'recipe': digest(recipe),
                      'input_sha256': case['input_sha256'],
                      'archive_sha256': case['archive_sha256'],
                      'reference_sha256': case['reference_sha256']})
    return {'agents': agents, 'tasks': tasks, 'attempts': data['attempts'],
            'seed': data['seed'], 'python': data['python']['version'],
            'requirements': data['python_environment']['requirements'],
            'pack_manifest_sha256': data['pack_verification']['manifest_sha256'],
            'direction_sha256': data['vector']['sha256'],
            'settings': {'context': 200000, 'think_level': 75, 'batch': 'off',
                         'seconds': 900, 'sampling': 'native', 'draft': 'native',
                         'experts': 'native', 'loop_handling': 'native', 'strength_B': 1},
            'scripts': {f.name: digest(f) for f in sorted(here.glob('*.py'))}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    text = json.dumps(receipt(args.frozen), indent=2, sort_keys=True) + '\n'
    with args.output.open('x') as f:
        f.write(text)
