"""Compatibility imports for Ridge fitting and saved-artifact inference."""

from quant.models.linear.ridge import _ridge_fit_predict, predict_ridge_from_artifact

__all__ = ["_ridge_fit_predict", "predict_ridge_from_artifact"]
