"""Sphinx configuration used to generate the API section of the eleanor website.

The website itself (https://adina.feinste.in/eleanor) is a hand-styled page on the
``gh-pages`` branch. ``docs/build_site.py`` runs Sphinx with this configuration and
splices the resulting API documentation into that page, so the API section always
reflects the docstrings in the code. Edit docstrings, not the generated HTML.
"""
import os
import sys

sys.path.insert(0, os.path.abspath('..'))

project = 'eleanor'
author = 'Adina D. Feinstein and the eleanor team'
copyright = '2018-2026, Adina D. Feinstein'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
]

master_doc = 'api'
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']
autodoc_member_order = 'bysource'
autodoc_default_options = {'members': True, 'show-inheritance': False}
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = False
html_theme = 'basic'          # only the API markup is used; the site supplies the styling
