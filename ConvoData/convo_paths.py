"""
Puts every ConvoData code folder on the import path, so scripts in one folder can import modules in
another (for example figures/ importing common/ridge_encoding_core.py). Each script that imports
project modules starts with:

    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import convo_paths
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_FOLDERS = ['common', 'embeddings', 'neural_data', 'encoding', 'interactions', 'rsa', 'pairs', 'word_nonword', 'figures']

for _d in reversed(CODE_FOLDERS):
    _p = os.path.join(HERE, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
