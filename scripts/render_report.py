"""Render saved results with this Pixi Python; no training or inference dependency."""
from pathlib import Path
import json
import os
import platform
import shutil
import subprocess
import sys

from report_results import digest, load_result

ROOT = Path(__file__).resolve().parents[1]


def main():
    executable = shutil.which('quarto')
    if not executable:
        raise SystemExit('Quarto is missing. Run pixi add quarto, then retry pixi run report.')
    inputs = {}
    for kind in ['released-evaluation', 'training-demo']:
        result = load_result(ROOT, kind, optional=(kind == 'training-demo'))
        inputs[kind] = None if result is None else {
            'run_directory': result['folder'].relative_to(ROOT).as_posix(),
            'fingerprint': result['manifest']['fingerprint'],
            'pointer_sha256': result['pointer_sha256'],
            'manifest_sha256': result['manifest_sha256']}
    print('Rendering verified saved results. No training or inference will run.', flush=True)
    env = os.environ.copy()
    env['QUARTO_PYTHON'] = sys.executable
    env['MPLBACKEND'] = 'Agg'
    subprocess.run([executable, 'render', 'reports/bloodmnist-report.qmd'],
                   cwd=ROOT, env=env, check=True)
    for kind, record in inputs.items():
        pointer = ROOT / 'results' / kind / 'latest.json'
        if (record is None and pointer.exists()) or (record is not None and digest(pointer) != record['pointer_sha256']):
            raise RuntimeError('A result pointer changed during rendering; rerun the report.')
    html = ROOT / 'reports/bloodmnist-report.html'
    if not html.is_file():
        raise RuntimeError('Quarto finished but the expected HTML file is missing')
    evidence = {'results': inputs, 'python': platform.python_version(),
                'quarto': subprocess.check_output([executable, '--version'], text=True).strip(),
                'render_lockfile_sha256': digest(ROOT / 'pixi.lock'),
                'sources': {name: digest(ROOT / name) for name in [
                    '_quarto.yml', 'reports/bloodmnist-report.qmd',
                    'scripts/report_results.py', 'scripts/render_report.py']},
                'html_sha256': digest(html)}
    out = ROOT / 'results/report'
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / 'render-manifest.json.tmp'
    temporary.write_text(json.dumps(evidence, indent=2) + '\n', encoding='utf-8')
    temporary.replace(out / 'render-manifest.json')
    print('Report:', html)
    print('Render provenance: results/report/render-manifest.json')


if __name__ == '__main__':
    main()
