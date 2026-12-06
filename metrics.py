import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred, names):
    rows = []

    for i, name in enumerate(names):
        yt = np.asarray(y_true[:, i], dtype=np.float64)
        yp = np.asarray(y_pred[:, i], dtype=np.float64)

        error = yp - yt
        abs_error = np.abs(error)

        mae = mean_absolute_error(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        r2 = r2_score(yt, yp)

        # Normalized RMSE relative to target standard deviation.
        target_std = np.std(yt)
        nrmse = rmse / target_std if target_std > 1e-12 else np.nan

        # Relative L2 error is usually more meaningful than MAPE
        # for FEM fields that can cross zero.
        l2_rel = np.linalg.norm(error) / max(np.linalg.norm(yt), 1e-12)

        corr = np.corrcoef(yt, yp)[0, 1] if len(yt) > 1 else np.nan

        rows.append({
            "output": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "NRMSE": nrmse,
            "Relative_L2": l2_rel,
            "Correlation": corr,
            "Max_Absolute_Error": np.max(abs_error),
            "Median_Absolute_Error": np.median(abs_error),
            "P95_Absolute_Error": np.percentile(abs_error, 95),
            "True_Min": np.min(yt),
            "True_Max": np.max(yt),
            "Pred_Min": np.min(yp),
            "Pred_Max": np.max(yp),
        })

    return pd.DataFrame(rows)


def nodewise_relative_error(y_true, y_pred, eps=1e-8):
    return np.abs(y_pred - y_true) / (np.abs(y_true) + eps)


def per_case_metrics(records, names):
    """
    records: list of dicts with case_id, y_true, y_pred.
    Produces one row per case and output.
    """
    rows = []

    for record in records:
        case_id = record["case_id"]
        yt = record["y_true"]
        yp = record["y_pred"]

        for i, name in enumerate(names):
            true_i = yt[:, i]
            pred_i = yp[:, i]
            err = pred_i - true_i

            rows.append({
                "case_id": case_id,
                "output": name,
                "MAE": np.mean(np.abs(err)),
                "RMSE": np.sqrt(np.mean(err ** 2)),
                "R2": r2_score(true_i, pred_i),
                "Relative_L2": np.linalg.norm(err) /
                              max(np.linalg.norm(true_i), 1e-12),
                "Max_Abs_Error": np.max(np.abs(err)),
            })

    return pd.DataFrame(rows)
