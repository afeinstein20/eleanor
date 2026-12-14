"""Regenerate the API section of the eleanor website from the docstrings.

The website (https://adina.feinste.in/eleanor) is the hand-styled ``index.html`` on the
``gh-pages`` branch. This script

1. runs Sphinx (``docs/conf.py`` + ``docs/api.rst``) to render the docstrings,
2. splices the rendered API into ``index.html`` between the ``AUTO-GENERATED API`` markers,
3. rebuilds the API entries of the sidebar between the ``AUTO-GENERATED API NAV`` markers, and
4. updates the version and "last updated" date shown on the page (``AUTO-GENERATED VERSION``
   and ``AUTO-GENERATED DATE`` markers).

Everything outside the markers (layout, Getting Started, FAQ, Changelog, ...) is left
untouched, so the site keeps its look and hand-written content.

Usage::

    python docs/build_site.py --site path/to/gh-pages-checkout

It is run automatically by ``.github/workflows/docs.yml`` on every push to ``main``.
"""
import argparse
import datetime
import os
import re
import sys
import tempfile

from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

MARKERS = {
    'api': ('<!-- AUTO-GENERATED API: START (built from docstrings by docs/build_site.py; do not edit) -->',
            '<!-- AUTO-GENERATED API: END -->'),
    'nav': ('<!-- AUTO-GENERATED API NAV: START -->', '<!-- AUTO-GENERATED API NAV: END -->'),
    'version': ('<!-- AUTO-GENERATED VERSION: START -->', '<!-- AUTO-GENERATED VERSION: END -->'),
    'date': ('<!-- AUTO-GENERATED DATE: START -->', '<!-- AUTO-GENERATED DATE: END -->'),
}
INLINE = ('version', 'date')       # markers that wrap a single inline value

# Newer Sphinx writes signatures with <span>s where Sphinx 3 (used for the original page)
# wrote <code>; give them the site's existing <code> styling so the API looks unchanged.
API_CSS = """<style>
  #idocs_api .sig-prename, #idocs_api .sig-name {
    font-family: SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    font-size: 87.5%; color: #e83e8c; background-color: #f9f2f4; padding: 2px 5px; border-radius: 4px;
  }
  #idocs_api .sig-prename { margin-right: 1px; }
  #idocs_api dl.py > dt { word-wrap: break-word; }
  #idocs_api .admonition { padding: .75rem 1.25rem; margin-bottom: 1rem; border: 1px solid transparent;
    border-radius: .25rem; color: #856404; background-color: #fff3cd; border-color: #ffeeba; }
  #idocs_api .admonition.note { color: #0c5460; background-color: #d1ecf1; border-color: #bee5eb; }
  #idocs_api .admonition-title { font-weight: 600; margin-bottom: .25rem; }
</style>"""


def eleanor_version():
    text = open(os.path.join(REPO, 'eleanor', 'version.py')).read()
    return re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text).group(1)


def run_sphinx(build_dir):
    from sphinx.cmd.build import build_main
    status = build_main(['-q', '-E', '-b', 'html', HERE, build_dir])
    if status != 0:
        sys.exit('Sphinx build failed (exit status {}).'.format(status))
    return os.path.join(build_dir, 'api.html')


def render_api(api_html):
    """Return (api_block_html, nav_html) from the Sphinx output."""
    soup = BeautifulSoup(open(api_html, encoding='utf-8').read(), 'html.parser')
    groups = []
    for section in soup.find_all('section'):
        heading = section.find(['h2'], recursive=False)
        if heading is None:
            continue
        title = heading.get_text().replace('¶', '').strip()
        match = re.match(r'^(.*?)\s*\[(\w+)\]$', title)
        if not match:
            continue
        label, anchor = match.groups()
        heading.decompose()
        body = ''.join(str(child) for child in section.children).strip()
        groups.append((label, anchor, body))
    if not groups:
        sys.exit('No API sections found in {}; check docs/api.rst.'.format(api_html))

    blocks = [API_CSS]
    for label, anchor, body in groups:
        blocks.append('<div class="api-group" id="{}">\n{}\n</div>'.format(anchor, body))
    api_block = '\n'.join(blocks)
    nav = '\n'.join('        <li class="nav-item"><a class="nav-link" href="#{}">{}</a></li>'.format(anchor, label)
                    for label, anchor, _ in groups)
    return api_block, nav, [label for label, _, _ in groups]


def splice(text, key, new):
    start, end = MARKERS[key]
    if start not in text or end not in text:
        sys.exit('index.html is missing the {!r} markers:\n  {}\n  {}'.format(key, start, end))
    pattern = re.compile(re.escape(start) + '.*?' + re.escape(end), re.S)
    if key in INLINE:                      # may appear several times (e.g. logo and header)
        return pattern.sub(lambda _: start + new + end, text)
    return pattern.sub(lambda _: start + '\n' + new + '\n' + end, text, count=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--site', required=True, help='checkout of the gh-pages branch')
    parser.add_argument('--build-dir', default=None, help='Sphinx build directory (default: temporary)')
    args = parser.parse_args()

    index = os.path.join(args.site, 'index.html')
    build_dir = args.build_dir or tempfile.mkdtemp(prefix='eleanor-docs-')
    api_block, nav, labels = render_api(run_sphinx(build_dir))
    version = 'v' + eleanor_version()

    with open(index, encoding='utf-8', newline='') as f:
        raw = f.read()
    crlf = '\r\n' in raw                  # index.html uses Windows line endings; keep them
    old = raw.replace('\r\n', '\n')
    new = splice(old, 'api', api_block)
    new = splice(new, 'nav', nav)
    new = splice(new, 'version', version)
    if new == old:
        print('index.html already up to date ({}).'.format(version))
        return
    # something changed, so also bump the "last updated" date
    today = datetime.date.today()
    new = splice(new, 'date', '{} {}, {}'.format(today.day, today.strftime('%B'), today.year))
    if crlf:
        new = new.replace('\n', '\r\n')
    with open(index, 'w', encoding='utf-8', newline='') as f:
        f.write(new)
    print('Updated {} for {}: API sections {}'.format(index, version, ', '.join(labels)))


if __name__ == '__main__':
    main()
