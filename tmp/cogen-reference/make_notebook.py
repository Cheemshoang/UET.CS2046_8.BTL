import json
from pathlib import Path
from textwrap import dedent


notebook = json.loads(Path('D:/cogen_stage1_rq_kaggle.ipynb').read_text(encoding='utf-8'))


def replace(index, source):
    notebook['cells'][index]['source'] = dedent(source).strip() + '\n'


replace(0, '''
    # CoGen Stage I + RQ on Kaggle — POG paper preset

    Attach the new POG dataset, enable **GPU** and **Internet**, then run all cells.
    This uses `Cheemshoang/cornac`, branch `feat/Cogen`, with an independent copy
    of **`COGEN_PAPER_POG_CONFIG`**. The original notebook is unchanged.

    Expected files: `count.json`, `content_feature.pt`, `description_feature.pt`,
    `item_cf_feature.pt`, `bi_train.txt`, `bi_valid_input.txt`, `bi_valid_gt.txt`,
    `bi_test_input.txt`, and `bi_test_gt.txt`. Feature row **i** must represent item
    ID **i** (zero-based). Each feature file must contain a 2D PyTorch tensor.
    Bundle files may use `bundle_id, item_id, item_id, ...` lists or whitespace
    separated rows; a two-column row is a single bundle–item pair.

    This runs the continuous completion encoder, then residual quantization.
    `bi_full.txt`, `ui_full.txt`, `item_info.json`, and `pog_LightGCN_bi_feature.pt`
    are not required for Stage I. The CF input is **`item_cf_feature.pt`**, matching
    the official completion loader. Stage II and LightGCN training are outside
    this notebook.

    Sources: [Cornac POG paper dictionary](https://github.com/Cheemshoang/cornac/blob/feat/Cogen/cornac/models/cogen/cogen_config.py),
    [official dataset settings](https://github.com/y2q109/CoGen/blob/main/config.yaml),
    [official completion loader](https://github.com/y2q109/CoGen/blob/main/completion/dataset_comp.py).
''')

replace(1, '''
    import subprocess
    import sys
    from pathlib import Path

    REPO_DIR = Path('/kaggle/working/cornac')
    if not REPO_DIR.exists():
        subprocess.run([
            'git', 'clone', '--depth', '1', '--branch', 'feat/Cogen',
            'https://github.com/Cheemshoang/cornac.git', str(REPO_DIR),
        ], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', str(REPO_DIR)], check=True)
    CORNAC_COMMIT = subprocess.check_output(
        ['git', '-C', str(REPO_DIR), 'rev-parse', 'HEAD'], text=True,
    ).strip()
    print('Cornac commit:', CORNAC_COMMIT)
''')

replace(2, '''
    import json
    from collections import Counter
    from pathlib import Path

    import numpy as np
    import torch

    import cornac
    from cornac.data import FeatureModality
    from cornac.eval_methods import BundleConstructionEvaluation
    from cornac.metrics import NDCG, Recall
    from cornac.models.cogen import COGEN_PAPER_POG_CONFIG, CoGen

    DATA_DIR = None  # Set Path('/kaggle/input/your-dataset-folder') if several datasets match.
    REQUIRED_FILES = (
        'count.json', 'content_feature.pt', 'description_feature.pt', 'item_cf_feature.pt',
        'bi_train.txt', 'bi_valid_input.txt', 'bi_valid_gt.txt',
        'bi_test_input.txt', 'bi_test_gt.txt',
    )
    if DATA_DIR is None:
        matches = sorted({
            path.parent for path in Path('/kaggle/input').rglob('content_feature.pt')
            if all((path.parent / name).is_file() for name in REQUIRED_FILES)
        })
        if len(matches) != 1:
            raise ValueError(f'Expected one POG dataset; found {matches}. Set DATA_DIR explicitly.')
        DATA_DIR = matches[0]
    DATA_DIR = Path(DATA_DIR)
    missing = [name for name in REQUIRED_FILES if not (DATA_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing files in {DATA_DIR}: {missing}')

    OUTPUT_DIR = Path('/kaggle/working/cogen_stage1_rq_pog')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SEED = 2026

    config = dict(COGEN_PAPER_POG_CONFIG)
    config['use_rq'] = True
    print('Data:', DATA_DIR)
    print('Device:', DEVICE)
    print('POG paper hyperparameters:', json.dumps(config, indent=2))
''')

replace(3, '''
    count = json.loads((DATA_DIR / 'count.json').read_text(encoding='utf-8'))
    for key in ('#I', '#B'):
        if type(count.get(key)) is not int or count[key] <= 0:
            raise ValueError(f'count.json must contain a positive integer {key}.')

    def load_feature(name):
        tensor = torch.load(DATA_DIR / name, map_location='cpu', weights_only=True)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            raise ValueError(f'{name} must contain a 2D tensor.')
        array = tensor.detach().float().numpy()
        if array.shape[0] != count['#I'] or array.shape[1] == 0:
            raise ValueError(f'{name}: shape {array.shape} disagrees with #I={count["#I"]}.')
        if not np.isfinite(array).all():
            raise ValueError(f'{name} contains NaN or infinite features.')
        return array

    image = load_feature('content_feature.pt')
    text = load_feature('description_feature.pt')
    cf = load_feature('item_cf_feature.pt')
    feature_dims = (image.shape[1], text.shape[1], cf.shape[1])
    features = np.concatenate((image, text, cf), axis=1)
    item_ids = [str(i) for i in range(len(features))]
    if min(config['kmeans_items'], len(item_ids)) * 4 < config['codebook_size']:
        raise ValueError('Too few items to initialize the POG paper codebook of 4096 entries.')
    print('Image / text / CF widths:', feature_dims)
    print('Items / bundles:', count['#I'], count['#B'])
    del image, text, cf
''')

replace(4, '''
    def read_pairs(path):
        pairs = []
        with path.open(encoding='utf-8') as stream:
            for lineno, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                fields = line.split(',') if ',' in line else line.split()
                try:
                    ids = [int(field) for field in fields]
                except ValueError as exc:
                    raise ValueError(f'{path.name}:{lineno}: expected integer IDs.') from exc
                if len(ids) < 2 or not 0 <= ids[0] < count['#B']:
                    raise ValueError(f'{path.name}:{lineno}: invalid bundle ID or missing items.')
                if any(not 0 <= iid < count['#I'] for iid in ids[1:]):
                    raise ValueError(f'{path.name}:{lineno}: item ID outside [0, #I).')
                pairs.extend((ids[0], iid) for iid in ids[1:])
        if not pairs:
            raise ValueError(f'{path.name} contains no bundle–item pairs.')
        return np.unique(np.asarray(pairs, dtype=np.int64), axis=0).astype(str)

    train = read_pairs(DATA_DIR / 'bi_train.txt')
    bundle_sizes = Counter(train[:, 0])
    train = train[[bundle_sizes[bid] >= 2 for bid in train[:, 0]]]
    if not len(train):
        raise ValueError('Training requires at least one bundle with two distinct items.')
    print('Dropped singleton training bundles:', sum(size < 2 for size in bundle_sizes.values()))

    val_input = read_pairs(DATA_DIR / 'bi_valid_input.txt')
    val_gt = read_pairs(DATA_DIR / 'bi_valid_gt.txt')
    test_input = read_pairs(DATA_DIR / 'bi_test_input.txt')
    test_gt = read_pairs(DATA_DIR / 'bi_test_gt.txt')
    for split, given, targets in (('validation', val_input, val_gt), ('test', test_input, test_gt)):
        if set(given[:, 0]) != set(targets[:, 0]):
            raise ValueError(f'{split}: inputs and targets must cover the same bundles.')
        if set(map(tuple, given)) & set(map(tuple, targets)):
            raise ValueError(f'{split}: an item occurs in both input and target for a bundle.')

    # Only bi_train trains full bundles; supplied held-out inputs remain fixed contexts.
    evaluation = BundleConstructionEvaluation.from_splits(
        train_data=train,
        val_data=val_gt,
        test_data=test_gt,
        val_input_data=val_input,
        test_input_data=test_input,
        fmt='BI',
        input_ratio=0.5,
        min_bundle_size=2,
        item_ids=item_ids,
        item_feature=FeatureModality(features=features, ids=item_ids.copy()),
        exclude_unknowns=False,
        seed=SEED,
        verbose=True,
    )
''')

replace(5, '''
    ## Train and evaluate

    The POG paper dictionary is used without hyperparameter overrides:
    **200 encoder epochs → 200 RQ epochs**, batch size **128**, embedding width
    **64**, **3** RQ levels with **4096** codewords each, learning rate **0.001**,
    weight decay **0.00001**, bundle ratio **0.5**, IR augmentation, contrastive
    temperature **0.01**, contrastive weight **0.5**, and no attention residual.
    This is the Cornac **paper** preset; it differs from the released-code preset.

    Validation selects checkpoints every 2 epochs; test evaluation follows
    training. Recall/NDCG@10/20 and Set-F1/Jaccard are saved with the fitted model.
    The saved configuration records all effective preset values, input location,
    seed, and installed Cornac commit. Results depend on the supplied features
    and splits; using the preset alone does not establish paper reproduction.
''')

replace(7, '''
    ## Save item codes, codebooks, and pooling weights

    - `item_codes.pt`: **(items, 4 channels, 3 RQ levels)**.
    - `codebooks.pt`: **(3 RQ levels, 4096 codewords, 64 dimensions)**.
    - `bundle_pool.pt`: trained pooling weights.
    - `item_ids.json`: original item ID for each exported row.
    - `config.json`: effective hyperparameters and run provenance.

    Sum the selected codewords across RQ levels to reconstruct an item channel.
    Results are written under `/kaggle/working/cogen_stage1_rq_pog`.
''')

source = ''.join(notebook['cells'][8]['source'])
source = source.replace('torch.save(torch.cat(item_codes), OUTPUT_DIR / "item_codes.pt")', '''item_codes = torch.cat(item_codes)
assert tuple(item_codes.shape) == (model.total_items, 4, config['rq_depth'])
assert item_codes.min().item() >= 0 and item_codes.max().item() < config['codebook_size']
torch.save(item_codes, OUTPUT_DIR / "item_codes.pt")''')
source = source.replace('"feature_dims": feature_dims,', '''"preset": "COGEN_PAPER_POG_CONFIG",
            "data_dir": str(DATA_DIR),
            "cf_file": "item_cf_feature.pt",
            "cornac_commit": CORNAC_COMMIT,
            "feature_dims": feature_dims,''')
replace(8, source)

for index, cell in enumerate(notebook['cells']):
    cell['id'] = f'cogen-pog-{index:02}'
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    cell['source'] = cell['source'].splitlines(keepends=True) if isinstance(cell['source'], str) else cell['source']

target = Path('D:/DeletemyAI/cogen_stage1_rq_pog_kaggle.ipynb')
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(target)
