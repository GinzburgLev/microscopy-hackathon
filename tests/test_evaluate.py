import numpy as np

from bmseg.evaluate import FOLDS, centreline_f1, dice, make_folds


def test_perfect_prediction_scores_one():
    m = np.zeros((64, 64), bool); m[30:33, 5:60] = True
    f1, p, r = centreline_f1(m, m, px_nm=5.0)
    assert f1 > 0.99 and dice(m, m) > 0.99


def test_tolerance_is_in_nm():
    gt = np.zeros((64, 64), bool); gt[30:33, 5:60] = True
    pred = np.roll(gt, 4, axis=0)                       # shifted 4 px
    assert centreline_f1(pred, gt, px_nm=10.0, tol_nm=60)[0] > 0.9   # 40 nm: inside tolerance
    assert centreline_f1(pred, gt, px_nm=30.0, tol_nm=60)[0] < 0.1   # 120 nm: outside


def test_folds_are_grouped_and_mixed():
    ids = [n for f in FOLDS for n in f]
    assert len(ids) == len(set(ids)) == 9
    px = {5: 15.61, 11: 5.51, 28: 5.51, 38: 5.51, 39: 5.51, 17: 3.38, 26: 3.38, 44: 3.38, 46: 3.38}
    for fold in make_folds(px):
        assert len({px[n] for n in fold}) >= 2
