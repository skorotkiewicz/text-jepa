"""Render a JevBench summary JSON file as a standalone HTML report."""

import argparse
import json
from html import escape
from pathlib import Path


def pct(value):
    return '—' if value is None else f'{value:.1%}'


def ms(value):
    return '—' if value is None else f'{value * 1000:.0f} ms'


def decimal(value):
    return '—' if value is None else f'{value:.3f}'


def render(summary):
    latency = summary.get('latency', {})
    models = escape(', '.join(summary.get('model_identities', [])) or 'Unknown model')
    version = escape(str(summary.get('version') or 'JevBench'))
    status = 'Complete' if summary.get('complete') else 'Incomplete'
    cards = (
        ('Accuracy', pct(summary.get('accuracy')),
         f"{summary['n_correct']:d} of {summary['n_scorable']:d} correct"),
        ('Coverage', pct(summary.get('coverage')),
         f"{summary['n_valid']:d} valid / {summary['n_attempted']:d} attempted"),
        ('Median latency', ms(latency.get('p50_s')), f"p95: {ms(latency.get('p95_s'))}"),
    )
    card_html = '\n'.join(
        f'<div><dt>{label}</dt><dd><strong>{value}</strong><small>{detail}</small></dd></div>'
        for label, value, detail in cards
    )
    rows = []
    for family, result in sorted(summary.get('per_family', {}).items()):
        accuracy = result.get('accuracy')
        bar = '' if accuracy is None else f'<meter min="0" max="1" value="{accuracy:.6f}" aria-hidden="true"></meter>'
        rows.append(
            f'<tr><th scope="row">{escape(family)}</th>'
            f"<td>{result['n_correct']:d} / {result['n_scorable']:d}</td>"
            f'<td>{bar}{pct(accuracy)}</td></tr>'
        )
    row_html = '\n'.join(rows) or '<tr><td colspan="3">No task families reported.</td></tr>'
    brier = decimal(summary.get('brier_mean'))
    ece = decimal(summary.get('ece', {}).get('ece'))
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>JevBench summary · {models}</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ max-width: 46rem; margin: 3rem auto; padding: 0 1rem;
        font: 1rem/1.5 system-ui, sans-serif; background: Canvas; color: CanvasText; }}
h1, p {{ margin: .25rem 0; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(10rem, 1fr)); gap: .75rem; margin: 1.5rem 0; }}
.cards div {{ padding: .8rem 1rem; border: 1px solid GrayText; border-radius: .6rem; }}
dd {{ margin: 0; }}
strong {{ display: block; font-size: 1.6rem; font-variant-numeric: tabular-nums; }}
table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: .45rem .3rem; border-bottom: 1px solid GrayText; }}
meter {{ width: clamp(2rem, 15vw, 8rem); margin-right: .55rem; }}
footer {{ margin-top: 1rem; }}
</style>
</head>
<body>
<main>
<h1>JevBench summary</h1>
<p>{models} · {version} · {status}</p>
<dl class="cards">
{card_html}
</dl>
<h2>By task family</h2>
<table>
<thead><tr><th scope="col">Family</th><th scope="col">Correct</th><th scope="col">Accuracy</th></tr></thead>
<tbody>
{row_html}
</tbody>
</table>
<footer><small>Brier score: {brier} · Expected calibration error: {ece}</small></footer>
</main>
</body>
</html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path, help='path to the exported summary.json')
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding='utf-8'))
    output = args.summary.with_suffix('.html')
    if output == args.summary:
        parser.error('the input must not already have an .html extension')
    output.write_text(render(summary), encoding='utf-8')
    print(f'HTML summary: {output}')


if __name__ == '__main__':
    main()
