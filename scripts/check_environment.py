"""Inspect binary builds before an expensive replay; optionally require the Windows lock."""
import argparse
import importlib.metadata
import importlib.util
import json
import platform
import site
import sys
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-locked', action='store_true')
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    import numpy as np
    import torch
    import torchvision
    from PIL import features

    versions = {name: importlib.metadata.version(name) for name in
                ['pillow', 'numpy', 'scipy', 'scikit-learn', 'matplotlib', 'threadpoolctl']}
    blas = np.__config__.show(mode='dicts')['Build Dependencies']['blas']
    jpeg = {'version': features.version('jpg'), 'libjpeg_turbo': features.version('libjpeg_turbo')}
    errors = []
    checked = 0
    origins = {name: importlib.util.find_spec(name).origin for name in
               ['PIL', 'numpy', 'scipy', 'sklearn', 'matplotlib', 'torch', 'torchvision', 'threadpoolctl']}
    if args.require_locked:
        if site.ENABLE_USER_SITE:
            errors.append('Disable user-site packages: conda env config vars set --prefix .conda-env PYTHONNOUSERSITE=1')
        for name, origin in origins.items():
            if not origin or not Path(origin).resolve().is_relative_to(Path(sys.prefix).resolve()):
                errors.append('Package imported from outside the environment: ' + name)
        if sys.platform != 'win32' or platform.machine().lower() not in {'amd64', 'x86_64'}:
            errors.append('The explicit lock targets Windows x86_64 only.')
        installed = {}
        for path in (Path(sys.prefix) / 'conda-meta').glob('*.json'):
            package = json.loads(path.read_text(encoding='utf-8'))
            installed[package.get('fn')] = package
        for line in (ROOT / 'environment-win64.explicit.txt').read_text(encoding='utf-8').splitlines():
            if not line.startswith('https://'):
                continue
            url, checksum = line.rsplit('#', 1)
            filename = Path(urlsplit(url).path).name
            package = installed.get(filename)
            if package is None or package.get('md5') != checksum:
                errors.append('Missing or different Conda build: ' + filename)
            else:
                checked += 1
        # A matching Python package version alone does not identify its binary build.
        if versions['pillow'] != '11.1.0' or jpeg != {'version': '9.0', 'libjpeg_turbo': None}:
            errors.append('Historical Pillow uses JPEG 9, without libjpeg-turbo; rebuild caches after changing it.')
        if 'mkl' not in str(blas.get('name', '')).lower():
            errors.append('Historical NumPy uses MKL, not the PyPI OpenBLAS build.')
        if torch.__version__ != '2.10.0+cu128' or torchvision.__version__ != '0.25.0+cu128':
            errors.append('Expected torch 2.10.0+cu128 and torchvision 0.25.0+cu128.')
    cuda = torch.cuda.is_available()
    if args.require_cuda and not cuda:
        errors.append('CUDA is unavailable; the complete training pipeline requires a CUDA GPU.')
    result = {
        'passed': not errors, 'python': platform.python_version(), 'platform': platform.platform(),
        'prefix': sys.prefix, 'versions': versions, 'torch': torch.__version__,
        'user_site_enabled': site.ENABLE_USER_SITE, 'module_origins': origins,
        'torchvision': torchvision.__version__, 'jpeg': jpeg, 'numpy_blas': blas,
        'cuda_available': cuda, 'gpu': torch.cuda.get_device_name(0) if cuda else None,
        'locked_conda_packages_checked': checked, 'errors': errors,
        'scope': 'Environment preflight, not a training or historical-metric verification.',
    }
    text = json.dumps(result, ensure_ascii=True, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
