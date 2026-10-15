"""One-off: convert models/face_spoofing.pkl (sklearn 0.19) to a pickle loadable by current sklearn."""
import sys, types, warnings
import numpy as np
warnings.simplefilter('ignore')
import joblib, joblib.numpy_pickle
import sklearn, sklearn.ensemble._forest, sklearn.tree._classes, sklearn.tree._tree as _tree

class TreeStub:
    def __init__(self, *args): self.args = args
    def __setstate__(self, s): self.state = s
    def __reduce__(self): raise RuntimeError

fake_tree = types.ModuleType('sklearn.tree._tree'); fake_tree.Tree = TreeStub
sys.modules.update({
    'sklearn.externals.joblib': joblib,
    'sklearn.externals.joblib.numpy_pickle': joblib.numpy_pickle,
    'sklearn.ensemble.forest': sklearn.ensemble._forest,
    'sklearn.tree.tree': sklearn.tree._classes,
})
real_tree_mod = sys.modules['sklearn.tree._tree']
sys.modules['sklearn.tree._tree'] = fake_tree
clf = joblib.load(sys.argv[1])
sys.modules['sklearn.tree._tree'] = real_tree_mod

dtype = _tree.NODE_DTYPE
for est in clf.estimators_:
    stub = est.tree_
    old = stub.state['nodes']
    nodes = np.zeros(old.shape, dtype=dtype)
    for name in old.dtype.names:
        nodes[name] = old[name]
    values = stub.state['values'].astype(np.float64)
    values /= values.sum(axis=-1, keepdims=True)  # sklearn>=1.4 stores class fractions, 0.19 stored counts
    state = dict(stub.state, nodes=nodes, values=values)
    t = _tree.Tree(*stub.args)
    t.__setstate__(state)
    est.tree_ = t
    for attr, val in [('monotonic_cst', None), ('n_features_in_', clf.n_features_ if hasattr(clf, 'n_features_') else t.n_features)]:
        if not hasattr(est, attr): setattr(est, attr, val)
if not hasattr(clf, 'n_features_in_'):
    clf.n_features_in_ = clf.estimators_[0].tree_.n_features
if not hasattr(clf, 'monotonic_cst'):
    clf.monotonic_cst = None
print(type(clf).__name__, len(clf.estimators_), 'features', clf.n_features_in_, 'classes', clf.classes_)
rng = np.random.default_rng(0)
print(clf.predict_proba(rng.uniform(0, 255, (3, clf.n_features_in_))))
joblib.dump(clf, sys.argv[2])
print('saved', sys.argv[2], 'with sklearn', sklearn.__version__)
