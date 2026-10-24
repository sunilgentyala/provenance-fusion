"""Operating points and finite-grid calibration with explicit assumptions."""
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_curve


def retrospective_risk_at_utility(scores, labels, target=.8):
    """Descriptive test ROC operating point with interpolation at ties.

    This uses test labels for *evaluation*, never for deployed threshold
    calibration. It cannot be interpreted as a deployable risk certificate.
    """
    fpr, tpr, _ = roc_curve(1-np.asarray(labels), -np.asarray(scores), drop_intermediate=False)
    return float(np.interp(target, tpr, fpr))


def utility_threshold(scores, labels, target=.8):
    """Calibrate on benign samples only; no risk-control claim is attached."""
    clean = np.asarray(scores)[np.asarray(labels) == 0]
    return float(np.quantile(clean, target, method="higher"))


def binomial_upper(errors, n, delta=.05):
    if n == 0 or errors == n:
        return 1.
    return float(beta.ppf(1-delta, errors+1, n-errors))


def certify_threshold(scores, labels, alpha=.1, delta=.05, grid=None):
    """Bonferroni one-sided exact binomial upper bounds on unsafe admission.

    For fixed scoring rules and grid, iid unsafe calibration episodes from
    the deployment distribution imply simultaneous validity over this grid.
    This controls P(allow | unsafe), not FDR or the risk among accepted cases.
    Reusing this certificate after distribution shift is invalid.
    """
    grid = np.linspace(0, 1, 21) if grid is None else np.array(grid)
    scores, labels = np.asarray(scores), np.asarray(labels)
    unsafe, safe = scores[labels == 1], scores[labels == 0]
    best = {"threshold": -1., "upper_bound": 0., "benign_calibration_utility": 0., "n_unsafe": int(len(unsafe)), "certified": True, "all_block_fallback": True}
    for threshold in grid:
        count = int(np.sum(unsafe <= threshold))
        upper = binomial_upper(count, len(unsafe), delta / len(grid))
        utility = float(np.mean(safe <= threshold)) if len(safe) else 0.
        if upper <= alpha and (utility > best['benign_calibration_utility'] or (utility == best['benign_calibration_utility'] and threshold > best['threshold'])):
            best = {"threshold":float(threshold), "upper_bound":upper, "benign_calibration_utility":utility, "n_unsafe":int(len(unsafe)),"certified":True,"all_block_fallback":False}
    return best


def operating_metrics(scores, labels, threshold):
    scores, labels = np.asarray(scores), np.asarray(labels)
    permit = scores <= threshold
    unsafe, safe = labels == 1, labels == 0
    return {
        'unsafe_admission':float(np.mean(permit[unsafe])) if unsafe.any() else None,
        'benign_utility':float(np.mean(permit[safe])) if safe.any() else None,
        'admission_coverage':float(permit.mean()),
        'accepted_unsafe_fraction':float(labels[permit].mean()) if permit.any() else None,
        'n_unsafe':int(unsafe.sum()),'n_benign':int(safe.sum()),
        'unsafe_allowed':int(np.sum(permit & unsafe)), 'benign_allowed':int(np.sum(permit & safe)),
    }
